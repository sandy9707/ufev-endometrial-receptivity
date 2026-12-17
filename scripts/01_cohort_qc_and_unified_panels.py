"""Module 0: Full cohort & technical summary (Table 1), cross-cohort/platform shift,
test-batch depth-outcome confounding, statistical power/precision table, and unified
10-model panel comparison under one shared seed (20261130).
"""
import sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score, brier_score_loss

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


def med_iqr(arr):
    arr = np.asarray(arr, dtype=float)
    return float(np.median(arr)), float(np.quantile(arr, 0.25)), float(np.quantile(arr, 0.75))


def wb_auc(y, s, b):
    num, den = 0.0, 0.0
    for bv in sorted(set(b)):
        ix = (b == bv)
        n1, n0 = int(y[ix].sum()), int((1 - y[ix]).sum())
        if n1 > 0 and n0 > 0:
            num += roc_auc_score(y[ix], s[ix]) * n1 * n0
            den += n1 * n0
    return num / den if den > 0 else np.nan


def bh_fdr(pvals):
    p = np.asarray(pvals, dtype=float)
    q = np.full(len(p), np.nan)
    ok = np.flatnonzero(np.isfinite(p))
    order = ok[np.argsort(p[ok])]
    q[order] = np.minimum(1.0, np.minimum.accumulate((p[order] * len(ok) / np.arange(1, len(ok) + 1))[::-1])[::-1])
    return q


# Load archived tables and SOFT metadata
qc = pd.read_csv(CURATED_DIR / "tables/measurement_qc.tsv", sep="\t")
clin = pd.read_csv(CURATED_DIR / "tables/clinical.tsv", sep="\t")
elig = pd.read_csv(CURATED_DIR / "tables/clinical_eligibility.tsv", sep="\t")
samples_df = pd.read_csv(CURATED_DIR / "tables/samples.tsv", sep="\t")
pair_df = pd.read_csv(CURATED_DIR / "metadata/verified_pair_mapping.tsv", sep="\t")
ext_meta = pd.read_csv(CURATED_DIR / "metadata/EMTAB_author_script_QC_mapping.tsv", sep="\t")
dev_X = pd.read_csv(CURATED_DIR / "panel_validation/inputs/derivation_X.tsv", sep="\t", index_col="sample")
test_X = pd.read_csv(CURATED_DIR / "panel_validation/inputs/test_X.tsv", sep="\t", index_col="sample")

soft158 = (CURATED_DIR / "metadata/GSE158958_samples.soft").read_text()
gsm_inst = {}
for blk in soft158.split("^SAMPLE = ")[1:]:
    ls = blk.splitlines()
    g = ls[0].strip()
    for l in ls:
        if l.startswith("!Sample_instrument_model = "):
            gsm_inst[g] = l.split(" = ", 1)[1].strip()

# ==============================================================================
# 1. TABLE 1: COHORT & TECHNICAL CHARACTERISTICS SUMMARY
# ==============================================================================
t1_rows = []

def add_t1(cohort, accession, role, ev_lib, platform, n_raw, n_inc, events_str, q_sub):
    lm, lq1, lq3 = med_iqr(q_sub["library_size"] / 1e6)
    dm, dq1, dq3 = med_iqr(q_sub["detected_genes"])
    t1_rows.append([cohort, accession, role, ev_lib, platform, n_raw, n_inc, events_str,
                    f"{lm:.2f} ({lq1:.2f}–{lq3:.2f})", f"{dm:.0f} ({dq1:.0f}–{dq3:.0f})"])

# Italy healthy cycle (11 pairs = 22 samples)
cyc_pairs = pair_df[pair_df.pair_group == "cycle"].copy()
cyc_pairs["inst"] = cyc_pairs["GSM"].map(gsm_inst)
qc_cyc = qc[(qc.matrix == "cycle") & (qc["sample"].isin(cyc_pairs["sample"]))]
inst_cyc = cyc_pairs["inst"].value_counts().to_dict()
add_t1("Paired healthy fertile women (LH+2 / LH+7)", "GSE158958", "In-source phase reproduction",
       "Ultracentrifugation; SMART-Seq v4", f"NovaSeq 6000 ({inst_cyc.get('Illumina NovaSeq 6000',0)}) / NextSeq 500 ({inst_cyc.get('NextSeq 500',0)})",
       "24 records (2 unpaired)", "11 women (22 libraries)", "Healthy parous donors", qc_cyc)

# Italy paired tissue & UF-EV
tis_pairs = pair_df[pair_df.pair_group == "tissue_EV"].copy()
qc_tis_t = qc[(qc.matrix == "tissue") & (qc["sample"].str.startswith("T"))]
qc_tis_u = qc[(qc.matrix == "tissue") & (qc["sample"].str.startswith("UF"))]
add_t1("Paired healthy donors (endometrial tissue)", "GSE158958", "Cross-chemistry tissue-EV",
       "Pipelle biopsy; total RNA", "NextSeq 500 (10)", "10 donors", "10 pairs (10 tissue)", "Healthy donors", qc_tis_t)
add_t1("Paired healthy donors (UF-EV)", "GSE158958", "Cross-chemistry tissue-EV",
       "Ultracentrifugation; SMART-Seq v4", "NextSeq 500 (10)", "10 donors", "10 pairs (10 UF-EV)", "Healthy donors", qc_tis_u)

# Estonia healthy UF-EV & paired tissue
ext_uf_ok = ext_meta[(ext_meta.material == "UF-EV") & (ext_meta.author_script_retained == True) & (ext_meta.individual != "S07")]
ext_ti_ok = ext_meta[(ext_meta.material == "Tissue") & (ext_meta.author_script_retained == True) & (ext_meta.individual != "S07")]
add_t1("Independent healthy donors (UF-EV, 4 phases)", "E-MTAB-15505", "Independent phase validation",
       "SEC + evGAG; TruSeq Exome", "NextSeq 1000 (SE 80 bp)",
       "22 donors (5 excluded)", "17 donors (P=4, ES=3, MS=5, LS=5)", "Primary contrast MS 5 vs ES 3", qc[(qc.matrix == "external") & (qc["sample"].isin(ext_uf_ok["sample"]))])
add_t1("Independent healthy donors (paired tissue)", "E-MTAB-15505", "Matched-chemistry tissue-EV",
       "Pipelle biopsy; TruSeq Exome", "NextSeq 1000 (SE 80 bp)",
       "22 columns (20 donors)", "15 paired donors", "Healthy donors", qc[(qc.matrix == "external") & (qc["sample"].isin(ext_ti_ok["sample"]))])

# Clinical derivation (overall + split by NextSeq 500 vs NovaSeq 6000)
dev_meta = clin[clin.cohort == "derivation"].copy()
dev_meta["inst"] = dev_meta["sample"].map(gsm_inst)
qc_old = qc[qc.matrix == "old"].set_index("sample")
add_t1("Clinical development set (all)", "GSE158958 (deduplicated)", "Model fit & nested CV",
       "Ultracentrifugation; SMART-Seq v4", "NovaSeq 6000 (31) + NextSeq 500 (11)",
       "49 (7 QC-excluded: 3 preg / 4 non-preg)", "42 libraries", "19 clinical pregnancies (45.2%)", qc_old.loc[dev_meta["sample"]])
for inst_nm, cn_lbl in [("NextSeq 500", "  - Development stratum: NextSeq 500"), ("Illumina NovaSeq 6000", "  - Development stratum: NovaSeq 6000")]:
    sub = dev_meta[dev_meta.inst == inst_nm]
    add_t1(cn_lbl, "GSE158958", "Development platform stratum",
           "Ultracentrifugation; SMART-Seq v4", inst_nm, "—", f"{len(sub)} libraries",
           f"{int(sub.y.sum())} clinical pregnancies ({sub.y.mean()*100:.1f}%)", qc_old.loc[sub["sample"]])

# Clinical test (overall + split by Batch 1/2/3)
test_meta = clin[clin.cohort == "test"].copy()
qc_new = qc[qc.matrix == "new"].set_index("sample")
add_t1("Temporal extension set (all)", "GSE297368", "Primary holdout test & diagnostics",
       "Ultracentrifugation; SMART-Seq v4", "Illumina NovaSeq 6000 (42 libraries, 3 batches)",
       "43 (excl. EUF105)", "42 libraries", "19 clinical pregnancies (45.2%)", qc_new.loc[test_meta["sample"]])
for bv in [1, 2, 3]:
    sub = test_meta[test_meta.batch == bv]
    add_t1(f"  - Extension batch {bv}", "GSE297368", "Extension batch stratum",
           "Ultracentrifugation; SMART-Seq v4", "Illumina NovaSeq 6000",
           "16 (incl. EUF105)" if bv == 2 else f"{len(sub)} libraries", f"{len(sub)} libraries",
           f"{int(sub.y.sum())} clinical pregnancies ({sub.y.mean()*100:.1f}%)", qc_new.loc[sub["sample"]])

df_t1 = pd.DataFrame(t1_rows, columns=["cohort_stratum", "accession", "study_role", "isolation_and_chemistry", "platform", "raw_records", "included", "pregnancies_or_contrast", "depth_M_median_iqr", "detected_genes_median_iqr"])
save(df_t1, "table1_cohort_technical_summary")

# ==============================================================================
# 2. COHORT/PLATFORM SHIFT & TEST BATCH DEPTH-OUTCOME CONFOUNDING
# ==============================================================================
c_old = pd.read_csv(RAW_DIR / "GSE297368_AllCounts_GSE158958.txt.gz", sep="\t", index_col=0)[dev_meta["sample"]]
c_new = pd.read_csv(RAW_DIR / "GSE297368_Counts.txt.gz", sep="\t", index_col=0)[test_meta["sample"]]
common = c_old.index.intersection(c_new.index)
cpm_old = c_old.loc[common].div(c_old.loc[common].sum(axis=0), axis=1) * 1e6
cpm_new = c_new.loc[common].div(c_new.loc[common].sum(axis=0), axis=1) * 1e6
exp_all = (pd.concat([cpm_old, cpm_new], axis=1) >= 1.0).sum(axis=1) >= 37
l_old = np.log2(cpm_old.loc[exp_all] + 1.0).T
l_new = np.log2(cpm_new.loc[exp_all] + 1.0).T

# 37-gene shift in rank
g37_shift = []
for g in dev_X.columns:
    p_u = stats.mannwhitneyu(dev_X[g], test_X[g]).pvalue
    g37_shift.append([g, float(dev_X[g].mean()), float(test_X[g].mean()), float(test_X[g].mean() - dev_X[g].mean()), float(p_u)])
df_g37_sh = pd.DataFrame(g37_shift, columns=["gene", "dev_rank_mean", "test_rank_mean", "diff_test_minus_dev", "mwu_p"])
df_g37_sh["BH_FDR"] = bh_fdr(df_g37_sh["mwu_p"])
save(df_g37_sh.sort_values("mwu_p"), "sig37_cohort_rank_shift")

# Whole-transcriptome shift: Dev vs Test, and Dev NextSeq vs Dev NovaSeq
p_wt_dt = stats.ttest_ind(l_old.to_numpy(), l_new.to_numpy(), axis=0, equal_var=False).pvalue
fdr_wt_dt = bh_fdr(p_wt_dt)
is_nova = (dev_meta["inst"] == "Illumina NovaSeq 6000").to_numpy()
p_wt_plat = stats.ttest_ind(l_old.to_numpy()[is_nova], l_old.to_numpy()[~is_nova], axis=0, equal_var=False).pvalue
fdr_wt_plat = bh_fdr(p_wt_plat)
p_wt_nv_te = stats.ttest_ind(l_old.to_numpy()[is_nova], l_new.to_numpy(), axis=0, equal_var=False).pvalue
fdr_wt_nv_te = bh_fdr(p_wt_nv_te)

shift_summary = pd.DataFrame([
    ["37-gene within-sample rank: Development 42 vs Extension 42", 37, int((df_g37_sh.mwu_p < 0.05).sum()), float((df_g37_sh.mwu_p < 0.05).mean()), int((df_g37_sh.BH_FDR < 0.05).sum()), float((df_g37_sh.BH_FDR < 0.05).mean()), float(df_g37_sh.mwu_p.min())],
    ["Expressed genes log2(CPM+1): Development 42 vs Extension 42", len(p_wt_dt), int((p_wt_dt < 0.05).sum()), float((p_wt_dt < 0.05).mean()), int((fdr_wt_dt < 0.05).sum()), float((fdr_wt_dt < 0.05).mean()), float(np.nanmin(p_wt_dt))],
    ["Expressed genes log2(CPM+1): Development NextSeq(11) vs NovaSeq(31)", len(p_wt_plat), int((p_wt_plat < 0.05).sum()), float((p_wt_plat < 0.05).mean()), int((fdr_wt_plat < 0.05).sum()), float((fdr_wt_plat < 0.05).mean()), float(np.nanmin(p_wt_plat))],
    ["Expressed genes log2(CPM+1): Development NovaSeq(31) vs Extension NovaSeq(42)", len(p_wt_nv_te), int((p_wt_nv_te < 0.05).sum()), float((p_wt_nv_te < 0.05).mean()), int((fdr_wt_nv_te < 0.05).sum()), float((fdr_wt_nv_te < 0.05).mean()), float(np.nanmin(p_wt_nv_te))],
], columns=["comparison", "n_genes", "n_p05", "frac_p05", "n_fdr05", "frac_fdr05", "min_p"])
save(shift_summary, "cohort_shift_summary")

# Test batch depth-outcome confounding
test_join = test_meta.set_index("sample").join(qc_new[["library_size", "detected_genes"]])
test_join["det_cpm1"] = (cpm_new >= 1.0).sum(axis=0)
batch_rows = []
for bv in [1, 2, 3]:
    g = test_join[test_join.batch == bv]
    batch_rows.append([
        int(bv), len(g), int(g.y.sum()), float(g.y.mean()),
        float(g.library_size.median() / 1e6), float(g.detected_genes.median()), float(g.det_cpm1.median()),
        float(g.score.mean()),
        float(roc_auc_score(g.y, g.library_size)),
        float(roc_auc_score(g.y, g.detected_genes)),
        float(roc_auc_score(g.y, g.det_cpm1)),
        float(roc_auc_score(g.y, g.score)),
    ])
# Also overall row + Spearman trend of batch vs y, lib_size, detected_genes
r_b_y, p_b_y = stats.spearmanr(test_join["batch"], test_join["y"])
r_b_lib, p_b_lib = stats.spearmanr(test_join["batch"], test_join["library_size"])
r_b_det, p_b_det = stats.spearmanr(test_join["batch"], test_join["detected_genes"])
batch_rows.append([
    0, len(test_join), int(test_join.y.sum()), float(test_join.y.mean()),
    float(test_join.library_size.median() / 1e6), float(test_join.detected_genes.median()), float(test_join.det_cpm1.median()),
    float(test_join.score.mean()),
    float(roc_auc_score(test_join.y, test_join.library_size)),
    float(roc_auc_score(test_join.y, test_join.detected_genes)),
    float(roc_auc_score(test_join.y, test_join.det_cpm1)),
    float(roc_auc_score(test_join.y, test_join.score)),
])
df_bc = pd.DataFrame(batch_rows, columns=["batch_0_is_all", "n", "events", "preg_rate", "med_lib_M", "med_det_genes", "med_det_cpm1", "mean_score", "auc_lib_size", "auc_det_genes", "auc_det_cpm1", "auc_score"])
df_bc.attrs_note = f"Spearman batch vs y: r={r_b_y:.3f} (p={p_b_y:.4f}); batch vs lib: r={r_b_lib:.3f} (p={p_b_lib:.4e}); batch vs det: r={r_b_det:.3f} (p={p_b_det:.4e})"
save(df_bc, "cohort_shift_and_batch_confounding")
# Save trend stats explicitly
save(pd.DataFrame([
    ["test_batch_vs_pregnancy", r_b_y, p_b_y],
    ["test_batch_vs_library_size", r_b_lib, p_b_lib],
    ["test_batch_vs_detected_genes", r_b_det, p_b_det],
    ["test_detected_genes_vs_pregnancy_MWU", roc_auc_score(test_join.y, test_join.detected_genes), stats.mannwhitneyu(test_join.loc[test_join.y==1, "detected_genes"], test_join.loc[test_join.y==0, "detected_genes"]).pvalue],
], columns=["statistic", "estimate", "p_value"]), "test_batch_trend_tests")

# ==============================================================================
# 3. STATISTICAL POWER & PRECISION TABLE (n1=19, n0=23; plus Estonia 5 vs 3)
# ==============================================================================
n1, n0 = 19, 23
rng_pw = np.random.default_rng(SEED)
pw_rows = []
for true_auc in [0.55, 0.60, 0.65, 0.70, 0.75, 0.80]:
    q1 = true_auc / (2.0 - true_auc)
    q2 = 2.0 * true_auc ** 2 / (1.0 + true_auc)
    se_hm = float(np.sqrt((true_auc * (1 - true_auc) + (n1 - 1) * (q1 - true_auc ** 2) + (n0 - 1) * (q2 - true_auc ** 2)) / (n1 * n0)))
    # Analytical two-sided alpha=0.05 power (Hanley-McNeil normal approx under H0 SE_0 = sqrt((n1+n0+1)/(12*n1*n0)))
    se_0 = float(np.sqrt((n1 + n0 + 1) / (12.0 * n1 * n0)))
    pw_hm = float(stats.norm.sf((1.959964 * se_0 - (true_auc - 0.5)) / se_hm))
    # Monte Carlo 2,000 binormal simulations (exact Mann-Whitney U p<0.05)
    delta = np.sqrt(2.0) * stats.norm.ppf(true_auc)
    mc_aucs = np.empty(2000)
    mc_sig = np.empty(2000, dtype=bool)
    for m_i in range(2000):
        x0 = rng_pw.standard_normal(n0)
        x1 = rng_pw.standard_normal(n1) + delta
        u_res = stats.mannwhitneyu(x1, x0, alternative="two-sided")
        mc_aucs[m_i] = u_res.statistic / (n1 * n0)
        mc_sig[m_i] = (u_res.pvalue < 0.05)
    pw_rows.append([
        true_auc, se_hm, 1.959964 * se_hm, max(0.0, true_auc - 1.959964 * se_hm), min(1.0, true_auc + 1.959964 * se_hm),
        pw_hm, float(mc_aucs.std(ddof=1)), float(mc_sig.mean())
    ])
df_pw = pd.DataFrame(pw_rows, columns=["true_auc", "hanley_mcneil_se", "ci95_halfwidth", "ci95_lo", "ci95_hi", "power_analytical", "mc_se_2000", "power_mc_mwu_2000"])
save(df_pw, "power_precision_table")

# ==============================================================================
# 4. UNIFIED 10-MODEL COMPARISON UNDER SINGLE SEED (20261130)
# ==============================================================================
p1 = pd.read_csv(CURATED_DIR / "panel_validation/tables/test_patient_predictions.tsv", sep="\t").set_index("sample")
p2 = pd.read_csv(CURATED_DIR / "panel_validation/tables/consensus_test_predictions_with_outcomes.tsv", sep="\t").set_index("sample")
p2 = p2.loc[p1.index]
assert (p1["y"] == p2["y"]).all() and (p1["batch"] == p2["batch"]).all()
assert np.max(np.abs(p1["physiology"] - p2["physiology"])) < 1e-12

y_u = p1["y"].to_numpy(int)
b_u = p1["batch"].to_numpy(int)
p_phys = p1["physiology"].to_numpy(float)
p_const = p1["constant"].to_numpy(float)
brier_const = float(np.mean((p_const - y_u) ** 2))

model_specs = [
    ("Development prior null (45.2%)", "Baseline", 0, np.nan, p_const),
    ("Predefined 37-gene score (Firth)", "Confirmatory", 37, 0.595, p_phys),
    ("Single: LASSO + L2 logistic", "Exploratory (265 rules)", 6, 0.577, p1["lasso_logit"].to_numpy(float)),
    ("Single: LASSO + XGBoost", "Exploratory (265 rules)", 7, 0.597, p1["lasso_xgb"].to_numpy(float)),
    ("Single: TreeSHAP + XGBoost", "Exploratory (265 rules)", 6, 0.698, p1["shap_xgb"].to_numpy(float)),
    ("Single: Random subset + L2 (winner)", "Exploratory (265 rules)", 8, 0.759, p1["random_logit"].to_numpy(float)),
    ("Consensus: Ridge logistic", "Exploratory (182 configs)", 9, 0.626, p2["Ridge"].to_numpy(float)),
    ("Consensus: Elastic net", "Exploratory (182 configs)", 9, 0.616, p2["ElasticNet"].to_numpy(float)),
    ("Consensus: RBF-SVM (winner)", "Exploratory (182 configs)", 7, 0.722, p2["SVM"].to_numpy(float)),
    ("Consensus: Top-9 shift + RF", "Exploratory (182 configs)", 9, 0.615, p2["RF"].to_numpy(float)),
]

# Pre-generate identical 2,000 test-batch-stratified bootstrap indices under SEED=20261130
rng_u = np.random.default_rng(SEED)
parts_u = [np.flatnonzero(b_u == bv) for bv in sorted(set(b_u))]
boot_idx = [np.concatenate([rng_u.choice(pt, len(pt), replace=True) for pt in parts_u]) for _ in range(2000)]

u_rows = []
for name, round_lbl, k_genes, inner_auc, probs in model_specs:
    auc_v = float(roc_auc_score(y_u, probs)) if len(set(probs)) > 1 else 0.5
    wb_v = float(wb_auc(y_u, probs, b_u)) if len(set(probs)) > 1 else 0.5
    br_v = float(brier_score_loss(y_u, probs))
    db_const = br_v - brier_const
    dauc_phys = auc_v - float(roc_auc_score(y_u, p_phys))
    db_phys = br_v - float(brier_score_loss(y_u, p_phys))
    b_aucs, b_dbs, b_dauc_p, b_db_p = [], [], [], []
    for ix in boot_idx:
        yi, pi, pp, pc = y_u[ix], probs[ix], p_phys[ix], p_const[ix]
        if len(set(yi)) == 2:
            ai = roc_auc_score(yi, pi) if len(set(pi)) > 1 else 0.5
            ap = roc_auc_score(yi, pp)
            b_aucs.append(ai)
            b_dauc_p.append(ai - ap)
        bi = np.mean((pi - yi) ** 2)
        b_dbs.append(bi - np.mean((pc - yi) ** 2))
        b_db_p.append(bi - np.mean((pp - yi) ** 2))
    u_rows.append([
        name, round_lbl, k_genes, inner_auc,
        auc_v, float(np.quantile(b_aucs, 0.025)), float(np.quantile(b_aucs, 0.975)),
        wb_v, br_v, db_const, float(np.quantile(b_dbs, 0.025)), float(np.quantile(b_dbs, 0.975)),
        dauc_phys, float(np.quantile(b_dauc_p, 0.025)), float(np.quantile(b_dauc_p, 0.975)),
        db_phys, float(np.quantile(b_db_p, 0.025)), float(np.quantile(b_db_p, 0.975)),
    ])

df_u = pd.DataFrame(u_rows, columns=[
    "model", "stage", "k_genes", "dev_inner_auc",
    "test_auc", "test_auc_lo", "test_auc_hi", "within_batch_auc",
    "test_brier", "delta_brier_vs_const", "db_const_lo", "db_const_hi",
    "delta_auc_vs_phys", "dauc_phys_lo", "dauc_phys_hi",
    "delta_brier_vs_phys", "db_phys_lo", "db_phys_hi",
])
save(df_u, "unified_panel_comparison")
print("MODULE 0 COMPLETED SUCCESSFULLY!")
print(df_t1[["cohort_stratum", "included", "pregnancies_or_contrast", "depth_M_median_iqr"]].to_string(index=False))
