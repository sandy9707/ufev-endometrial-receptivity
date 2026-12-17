#!/usr/bin/env python3
"""Independent verification and SHA-256 integrity manifest for reproducible outputs.

Independently recalculates core AUC and Brier metrics directly from archived
prediction matrices without importing modules 01-07, checks Giacomini et al. (2021)
Table SIV gene counts and simulation completeness, and writes SHA256_MANIFEST.tsv.
"""
import hashlib
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
CURATED_DIR = Path(os.environ.get("UFEV_CURATED_DIR", REPO_ROOT / "data" / "curated"))
OUT_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(os.environ.get("UFEV_OUT_DIR", REPO_ROOT / "outputs"))
TBL_DIR = OUT_DIR / "tables"


def manual_auc(y, s):
    y = np.asarray(y, dtype=int)
    s = np.asarray(s, dtype=float)
    pos = s[y == 1]
    neg = s[y == 0]
    wins = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(wins / (len(pos) * len(neg)))


checks = []

# 1. Verify unified_panel_comparison against prediction files by pairwise counting
p1 = pd.read_csv(CURATED_DIR / "panel_validation/tables/test_patient_predictions.tsv", sep="\t").set_index("sample")
p2 = pd.read_csv(CURATED_DIR / "panel_validation/tables/consensus_test_predictions_with_outcomes.tsv", sep="\t").set_index("sample").loc[p1.index]
u = pd.read_csv(TBL_DIR / "unified_panel_comparison.tsv", sep="\t")

col_map = {
    "Development prior null (45.2%)": p1["constant"],
    "Predefined 37-gene score (Firth)": p1["physiology"],
    "Single: LASSO + L2 logistic": p1["lasso_logit"],
    "Single: LASSO + XGBoost": p1["lasso_xgb"],
    "Single: TreeSHAP + XGBoost": p1["shap_xgb"],
    "Single: Random subset + L2 (winner)": p1["random_logit"],
    "Consensus: Ridge logistic": p2["Ridge"],
    "Consensus: Elastic net": p2["ElasticNet"],
    "Consensus: RBF-SVM (winner)": p2["SVM"],
    "Consensus: Top-9 shift + RF": p2["RF"],
}
y = p1["y"].to_numpy(int)
max_auc_err, max_br_err = 0.0, 0.0
for r in u.itertuples():
    s = col_map[r.model].to_numpy(float)
    a_ind = manual_auc(y, s)
    b_ind = float(np.mean((s - y) ** 2))
    max_auc_err = max(max_auc_err, abs(a_ind - r.test_auc))
    max_br_err = max(max_br_err, abs(b_ind - r.test_brier))
assert max_auc_err < 1e-12 and max_br_err < 1e-12
checks.append(f"PASS: 10 frozen models pairwise AUC & Brier match prediction files (max AUC err={max_auc_err:.2e}, max Brier err={max_br_err:.2e})")

# 2. Verify Giacomini et al. (2021) Table SIV parsed count == 161 (97+, 64-, 8 padj<0.05)
s4 = pd.read_csv(TBL_DIR / "giacomini2021_tableS4_parsed.tsv", sep="\t")
assert len(s4) == 161 and (s4.direction == "+").sum() == 97 and (s4.direction == "-").sum() == 64 and (s4.published_padj < 0.05).sum() == 8
checks.append(f"PASS: Giacomini et al. (2021) Table SIV exact count verified (161 total: 97 up, 64 down, 8 padj<0.05; {int(s4.in_clinical_matrices.sum())}/161 mapped)")

# 3. Verify 100 Monte Carlo standard-normal null runs completed with zero NaNs
nr = pd.read_csv(TBL_DIR / "leakage_audit_noise_runs.tsv", sep="\t")
n_pca_loo_out = len(nr[(nr["feature_method"] == "Top-4 principal components (PC1-4)") & (nr["cv_type"] == "loo") & (nr["mode"] == "leaky")])
n_pca_loo_in = len(nr[(nr["feature_method"] == "Top-4 principal components (PC1-4)") & (nr["cv_type"] == "loo") & (nr["mode"] == "leakfree")])
assert n_pca_loo_out == 100 and n_pca_loo_in == 100 and nr["auc"].notna().all()
checks.append(f"PASS: Standard-normal null 100-run simulation complete with zero NaNs (LOO out-of-CV={n_pca_loo_out}, in-fold={n_pca_loo_in})")

# 4. Verify required output tables exist and are non-empty
req_tables = [
    "table1_cohort_technical_summary.tsv",
    "cohort_shift_summary.tsv",
    "cohort_shift_and_batch_confounding.tsv",
    "test_batch_trend_tests.tsv",
    "power_precision_table.tsv",
    "unified_panel_comparison.tsv",
    "sig37_scale_nonlinear_sensitivity.tsv",
    "sig37_pooled84_and_marzanati_check.tsv",
    "sig37_cohort_rank_shift.tsv",
    "giacomini2021_tableS4_parsed.tsv",
    "giacomini2021_tableS4_validation.tsv",
    "giacomini2021_fdr8_diagnostic.tsv",
    "whole_transcriptome_leakfree.tsv",
    "genome_wide_consistency_and_skew.tsv",
    "global_composition_diagnostic.tsv",
    "leakage_audit_simulation.tsv",
    "leakage_audit_noise_runs.tsv",
    "healthy_vs_art_external_check.tsv",
    "harmonized_extended_diagnostics.tsv",
]
for fn in req_tables:
    fp = TBL_DIR / fn
    assert fp.exists() and fp.stat().st_size > 50, f"Missing or empty: {fp}"
checks.append(f"PASS: All {len(req_tables)} core output tables exist and are non-empty")

manifest_rows = []
for p in sorted(OUT_DIR.rglob("*")):
    if p.is_file() and p.name != "SHA256_MANIFEST.tsv":
        rel = p.relative_to(OUT_DIR).as_posix()
        manifest_rows.append([rel, p.stat().st_size, hashlib.sha256(p.read_bytes()).hexdigest()])
pd.DataFrame(manifest_rows, columns=["relative_path", "bytes", "sha256"]).to_csv(OUT_DIR / "SHA256_MANIFEST.tsv", sep="\t", index=False)

report = "# Independent Reproducibility Verification Report\n\n" + "\n".join(f"- {c}" for c in checks) + f"\n- Manifest files indexed: {len(manifest_rows)}\n"
(OUT_DIR / "VERIFICATION_REPORT.md").write_text(report, encoding="utf-8")
print(report)
