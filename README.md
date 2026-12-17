# Uterine Fluid Extracellular Vesicle Transcriptomic Receptivity Scoring and Clinical Pregnancy Prediction

Reproducible statistical analysis, nested cross-validation, batch-calibration, and within-batch permutation simulation scripts accompanying the manuscript:

> **Endometrial receptivity assessed through uterine fluid extracellular vesicle transcriptomics to evaluate its clinical pregnancy predictive value**
>
> Yue Wu, Yuting Xu, Li Tang*
> Department of Reproduction and Genetics, The First Affiliated Hospital of Kunming Medical University, Kunming 650032, Yunnan, China
> *Correspondence: `tanglikm@163.com`

---

## Study Overview

This repository implements the three-tier analytical framework used to re-evaluate five publicly deposited uterine fluid extracellular vesicle (UF-EV) and paired endometrial tissue raw RNA-sequencing count matrices:

1. **Outcome-free 37-gene within-sample percentile-rank receptivity score:** Evaluates physiological secretory maturation across paired urinary LH+2/LH+7 healthy fertile donors (`GSE158958`, *n* = 11 pairs) and independent four-phase healthy donors purified by size-exclusion chromatography and sequenced via TruSeq Exome capture (`E-MTAB-15505`, *n* = 17 UF-EV donors and 15 synchronous tissue-vesicle pairs).
2. **Deduplicated temporal holdout clinical pregnancy evaluation:** Fits single-predictor penalized Firth logistic regression on the clinical development cohort (`GSE158958`, *n* = 42, 19 clinical pregnancies) and evaluates the frozen model on newly deposited deduplicated same-center temporal extension libraries (`GSE297368`, *n* = 42, 19 clinical pregnancies after removing 42 identical re-deposited libraries and quality-excluded `EUF105`), reporting global Brier score difference (`DeltaBrier_global`), within-batch pair-weighted AUC, post-hoc batch-intercept recalibration, exhaustive `C(42,2) = 861` two-sample leave-out checks, nested-CV 37-gene sub-panel models, and purely inductive whole-transcriptome L2 classifiers.
3. **Controlled simulation of out-of-cross-validation outcome preselection bias:** Compares out-of-cross-validation nominal *P* < 0.05 transcript preselection plus co-expression and unassigned grey-module extraction against cross-fold unsupervised preprocessing with in-fold screening and strictly in-fold modeling across all 84 deduplicated clinical libraries under leave-one-out and 5-fold stratified cross-validation, paired with 100 within-batch outcome permutations.

---

## Public Data Sources

All analyzed raw transcriptomic count matrices and sample metadata are publicly accessible without restriction:

- **NCBI Gene Expression Omnibus (`GSE158958`):** Healthy paired LH+2/LH+7 UF-EV counts, paired endometrial tissue/UF-EV counts, clinical development cohort UF-EV counts (`GSE158958_counts_exp2.txt.gz`), and sample SOFT metadata (`GSE158958_samples.soft`) — Giacomini *et al.*, *Hum Reprod* 2021;**36**:2249-2274.
- **NCBI Gene Expression Omnibus (`GSE297368`):** Re-deposited development count matrix (`GSE297368_AllCounts_GSE158958.txt.gz`) and newly deposited temporal extension count matrix (`GSE297368_Counts.txt.gz`) — Marzanati *et al.*, *Sci Rep* 2025;**15**:35634.
- **ArrayExpress / BioStudies (`E-MTAB-15505`):** Four-phase healthy donor UF-EV and synchronous endometrial tissue TruSeq Exome count matrix — Apostolov *et al.*, *Hum Reprod Open* 2025;**2025**:hoaf010; Meltsov *et al.*, *medRxiv* 2026 (`10.64898/2026.05.18.26352867`).
- **Gene nomenclature reference:** HUGO Gene Nomenclature Committee complete gene set (`hgnc_complete_set.txt`).

Place raw repository matrices under `data/raw/` (or set `UFEV_RAW_DIR`) and curated alignment/QC metadata tables under `data/curated/` (or set `UFEV_CURATED_DIR`). Outputs are written to `outputs/` (or `UFEV_OUT_DIR`).

---

## Script Execution Pipeline & Fixed Random Seeds

Reference execution environment: Python 3.14.4 (`NumPy 2.4.4`, `SciPy 1.18.0`, `pandas 3.0.2`, `scikit-learn 1.9.0`, `XGBoost`, `SHAP`; compatible with Python >= 3.11 via `pip install -r requirements.txt`). Fixed deterministic random seeds: `20261023` (2,000 joint development-and-extension bootstrap resamples), `20261130` (2,000 three-batch conditional bootstraps, whole-transcriptome diagnostics, and 100 within-batch permutations), and `20261118` (nested cross-validation sub-panel search).

```bash
python3 scripts/01_cohort_qc_and_unified_panels.py
python3 scripts/02_extended_validation_and_preselection_simulation.py
python3 scripts/03_strict_infold_and_similarity_checks.py
python3 scripts/04_bootstrap_intervals_and_recalibration.py
python3 scripts/05_within_batch_100_permutations.py
python3 scripts/06_harmonize_extended_tables.py
python3 scripts/07_export_publication_figures.py
python3 scripts/08_independent_verify.py
```

---

## License & Authorship

Released under the [MIT License](LICENSE).

**Authors:** Yue Wu, Yuting Xu, Li Tang — Department of Reproduction and Genetics, The First Affiliated Hospital of Kunming Medical University, Kunming 650032, Yunnan, China.
