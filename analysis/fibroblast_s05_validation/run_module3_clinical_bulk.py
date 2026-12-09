"""Module 3: Clinical bulk cohort lineage-distortion audit across all 9 pretreatment
ICI cohorts (n=819 response-evaluable; 8 OS cohorts) + Braun WES tumor purity +
IMvigor210 immune phenotype + TLS/B-cell quick check (IMvigor210 vs melanoma).

Reuses exact cohort loading, GSVA, Cox PH (Efron), and REML meta-analysis logic from
source code/clinical_pancohort_benchmark/analysis_1_clinical_pancohort.py (read-only).
All outputs written exclusively to data/fibroblast_s05_validation/.
"""
from pathlib import Path
import importlib.util
import os
import sys
import numpy as np
import pandas as pd
import gseapy
from scipy.stats import rankdata, spearmanr, kruskal
from sklearn.metrics import roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(os.environ.get("NEUTIFN_ROOT", Path(__file__).resolve().parents[2]))
DATA = Path(os.environ.get("NEUTIFN_DATA", ROOT / "data"))
CODE = (
    Path(__file__).resolve().parents[1]
    if (Path(__file__).resolve().parents[1] / "clinical_pancohort_benchmark").exists()
    else (ROOT / "source code" if (ROOT / "source code").exists() else ROOT / "analysis")
)
MEM_PATH = (
    DATA / "clinical_pancohort_benchmark" / "source_fidelity_28sigs_membership.tsv"
    if (DATA / "clinical_pancohort_benchmark" / "source_fidelity_28sigs_membership.tsv").exists()
    else CODE / "clinical_pancohort_benchmark" / "source_fidelity_28sigs_membership.tsv"
)
OUT = DATA / "fibroblast_s05_validation"
OUT.mkdir(parents=True, exist_ok=True)

# Import read-only helpers from analysis_1_clinical_pancohort.py
os.environ["NEUTIFN_ROOT"] = str(ROOT)
os.environ["NEUTIFN_DATA"] = str(DATA)
spec_a1 = importlib.util.spec_from_file_location(
    "a1_mod", CODE / "clinical_pancohort_benchmark" / "analysis_1_clinical_pancohort.py"
)
a1 = importlib.util.module_from_spec(spec_a1)
spec_a1.loader.exec_module(a1)

STUDIES = ["Mariathasan", "Zhao", "Braun", "Gide", "Liu", "Hugo", "Kim", "Van Allen", "Riaz"]
CANCER_TYPES = {
    "Mariathasan": "Urothelial (Bladder)",
    "Zhao": "Glioblastoma",
    "Braun": "Renal (ccRCC)",
    "Gide": "Melanoma",
    "Liu": "Melanoma",
    "Hugo": "Melanoma",
    "Kim": "Gastric",
    "Van Allen": "Melanoma",
    "Riaz": "Melanoma",
}
CARCINOMA_STUDIES = {"Mariathasan", "Braun", "Kim"}
MELANOMA_STUDIES = {"Gide", "Liu", "Hugo", "Van Allen", "Riaz"}

EPI_MARKERS = ["EPCAM", "KRT8", "KRT18", "KRT19"]
MEL_MARKERS = ["MLANA", "PMEL", "TYR", "MITF"]


def load_target_sets():
    mem = pd.read_table(MEM_PATH)
    by_sig = {s: list(dict.fromkeys(g["gene"].tolist())) for s, g in mem.groupby("signature", sort=False)}
    sets = {
        "Fibroblast_S05": by_sig["Fibroblast S05"],
        "Fibroblast_S03": by_sig["Fibroblast S03"],
        "PanF_TBRS": by_sig["Pan-F-TBRS (CAF)"],
        "TLS_Bcell": by_sig["TLS / B-cell"],
        "Neut_IFN15": by_sig["NeutIFN-15"],
        "IFNg_6": by_sig["IFN-gamma-6"],
        "IMmotion150_Teff": by_sig["IMmotion150 Teff"],
        "Ayers_GEP18": by_sig["Ayers 18-gene GEP"],
        "ISG_RS": by_sig["ISG.RS"],
        "Epithelial_4": EPI_MARKERS,
    }
    return sets


def compute_midrank_scores(mat, sets):
    """Equal-weight within-specimen midrank percentile across all variable genes."""
    m = mat.loc[mat.max(axis=1) > mat.min(axis=1)]
    arr = m.to_numpy(dtype=float)
    n_genes, n_samp = arr.shape
    pct = np.empty_like(arr, dtype=float)
    for j in range(n_samp):
        pct[:, j] = rankdata(arr[:, j], method="average") / float(n_genes)
    pct_df = pd.DataFrame(pct, index=m.index, columns=m.columns)
    out = pd.DataFrame(index=m.columns)
    for k, genes in sets.items():
        present = [g for g in genes if g in pct_df.index]
        out[k] = pct_df.loc[present].mean(axis=0) if present else np.nan
    return out


def compute_marker_means(mat):
    out = pd.DataFrame(index=mat.columns)
    epi_p = [g for g in EPI_MARKERS if g in mat.index]
    mel_p = [g for g in MEL_MARKERS if g in mat.index]
    out["epi_mean_log2"] = mat.loc[epi_p].mean(axis=0) if epi_p else np.nan
    out["mel_mean_log2"] = mat.loc[mel_p].mean(axis=0) if mel_p else np.nan
    return out, epi_p, mel_p


def auc_ci_boot(y, s, seed, n_boot=2000):
    y = np.asarray(y, dtype=int)
    s = np.asarray(s, dtype=float)
    auc = float(roc_auc_score(y, s))
    rng = np.random.default_rng(seed)
    n = len(y)
    vals = []
    for _ in range(n_boot):
        ix = rng.integers(0, n, size=n)
        yb = y[ix]
        if yb.min() == yb.max():
            continue
        vals.append(roc_auc_score(yb, s[ix]))
    lo, hi = np.quantile(vals, [0.025, 0.975])
    return auc, float(lo), float(hi)


def main():
    sets = load_target_sets()

    corr_rows = []
    auc_rows = []
    cox_rows = []
    cov_rows = []
    tls_rows = []
    imvigor_pheno_rows = []
    braun_scatter_df = None
    all_pat_eval = []

    for idx_s, study in enumerate(STUDIES):
        print(f"=== Processing {study} ({CANCER_TYPES[study]}) ===", flush=True)
        mat, clin, is_imvigor = a1.load_study_matrix_and_clinical(study)
        gsva_es, coverage = a1.run_gsva(mat, sets)
        pct_es = compute_midrank_scores(mat, sets)
        m_means, epi_p, mel_p = compute_marker_means(mat)

        for sig, (p_n, t_n) in coverage.items():
            cov_rows.append(dict(study=study, cancer_type=CANCER_TYPES[study], signature=sig, present=p_n, total=t_n))

        # Combine GSVA, midrank percentile, and marker means
        gsva_ren = gsva_es.add_suffix("__gsva")
        pct_ren = pct_es.add_suffix("__pct")
        score_all = pd.concat([gsva_ren, pct_ren, m_means], axis=1)

        # Also extract TLS/B-cell raw log-expression gene diagnostics before deduplication
        tls_genes_present = [g for g in sets["TLS_Bcell"] if g in mat.index]
        tls_mat_log = mat.loc[tls_genes_present]  # log2(1+TPM) or Braun log2 upper-quartile

        if is_imvigor:
            clin_clean = clin.drop(columns=[c for c in ["Neut_IFN15", "IFNg_6"] if c in clin.columns])
            df = clin_clean.merge(score_all.reset_index().rename(columns={"index": "sample", "Name": "sample"}),
                                  on="sample", validate="one_to_one")
            df["os_months"] = pd.to_numeric(df["os"], errors="coerce")
            df["os_event"] = pd.to_numeric(df["censOS"], errors="coerce")
            agg_dict = {
                "response_class": "first",
                "os_months": "first",
                "os_event": "first",
                "Immune phenotype": "first",
                "Lund2": "first",
            }
            for c in score_all.columns:
                agg_dict[c] = "mean"
            df_pat = df.groupby("patient", as_index=False).agg(agg_dict)
            df_eval = df_pat.loc[df_pat.response_class.notna()].copy()
            # Map sample-level TLS matrix to response-evaluable samples
            eval_samples = df.loc[df.response_class.notna(), "sample"].tolist()
            tls_sub = tls_mat_log[eval_samples]
        else:
            df_pat = clin.join(score_all, how="inner").rename_axis("patient").reset_index()
            df_eval = df_pat.loc[df_pat.response_class.notna()].copy()
            tls_sub = tls_mat_log[df_eval["patient"].tolist()]

        df_eval["study"] = study
        df_eval["cancer_type"] = CANCER_TYPES[study]
        all_pat_eval.append(df_eval[["study", "cancer_type", "patient", "response_class", "os_months", "os_event",
                                     "Fibroblast_S05__gsva", "Fibroblast_S03__gsva", "PanF_TBRS__gsva",
                                     "Fibroblast_S05__pct", "Fibroblast_S03__pct", "PanF_TBRS__pct",
                                     "epi_mean_log2", "mel_mean_log2", "TLS_Bcell__gsva", "TLS_Bcell__pct"]])

        # 1) Symmetric correlations for Fibroblast S05, Fibroblast S03, and Pan-F-TBRS (both GSVA and midrank pct)
        for scoring in ["gsva", "pct"]:
            for focus_sig in ["Fibroblast_S05", "Fibroblast_S03", "PanF_TBRS"]:
                x = df_eval[f"{focus_sig}__{scoring}"].to_numpy(float)
                comps = [
                    ("Fibroblast_S03", df_eval[f"Fibroblast_S03__{scoring}"].to_numpy(float)),
                    ("PanF_TBRS", df_eval[f"PanF_TBRS__{scoring}"].to_numpy(float)),
                    ("Fibroblast_S05", df_eval[f"Fibroblast_S05__{scoring}"].to_numpy(float)),
                    ("Epi_4gene_mean_log2", df_eval["epi_mean_log2"].to_numpy(float)),
                    ("Epi_4gene_score", df_eval[f"Epithelial_4__{scoring}"].to_numpy(float)),
                    ("Mel_4gene_mean_log2", df_eval["mel_mean_log2"].to_numpy(float)),
                    ("Neut_IFN15", df_eval[f"Neut_IFN15__{scoring}"].to_numpy(float)),
                    ("IFNg_6", df_eval[f"IFNg_6__{scoring}"].to_numpy(float)),
                    ("IMmotion150_Teff", df_eval[f"IMmotion150_Teff__{scoring}"].to_numpy(float)),
                ]
                for cname, yv in comps:
                    if cname == focus_sig:
                        continue
                    valid = np.isfinite(x) & np.isfinite(yv)
                    if valid.sum() < 5:
                        continue
                    rho, lo, hi = a1.boot_spearman(x[valid], yv[valid], seed=20261207 + idx_s * 31 + len(cname) + len(focus_sig))
                    pval = float(spearmanr(x[valid], yv[valid]).pvalue)
                    corr_rows.append(dict(
                        study=study, cancer_type=CANCER_TYPES[study], n=int(valid.sum()),
                        scoring=scoring, focus_sig=focus_sig, comparator=cname,
                        rho=rho, ci_low=lo, ci_high=hi, p_value=pval,
                    ))

                # Braun WES tumor purity (both response-evaluable and all pretreatment with purity)
                if study == "Braun":
                    for scope_lbl, df_sc in [("response_evaluable", df_eval), ("all_pretreatment", df_pat)]:
                        sub_p = df_sc.dropna(subset=["purity", f"{focus_sig}__{scoring}"])
                        xp = sub_p[f"{focus_sig}__{scoring}"].to_numpy(float)
                        yp = sub_p["purity"].to_numpy(float)
                        rho, lo, hi = a1.boot_spearman(xp, yp, seed=20261207 + 777 + len(focus_sig))
                        pval = float(spearmanr(xp, yp).pvalue)
                        corr_rows.append(dict(
                            study=study, cancer_type=CANCER_TYPES[study], n=len(sub_p),
                            scoring=scoring, focus_sig=focus_sig,
                            comparator=f"WES_tumor_purity_{scope_lbl}",
                            rho=rho, ci_low=lo, ci_high=hi, p_value=pval,
                        ))

        if study == "Braun":
            braun_scatter_df = df_pat.dropna(subset=["purity"]).copy()
            braun_scatter_df.to_csv(OUT / "module3_braun_purity_patients.tsv", sep="\t", index=False)

        # IMvigor210 immune phenotype check (desert vs excluded vs inflamed)
        if study == "Mariathasan":
            for scoring in ["gsva", "pct"]:
                for sig in ["Fibroblast_S05", "Fibroblast_S03", "PanF_TBRS", "TLS_Bcell"]:
                    col = f"{sig}__{scoring}"
                    groups = []
                    for phen in ["desert", "excluded", "inflamed"]:
                        sub = df_eval.loc[df_eval["Immune phenotype"] == phen, col].dropna()
                        groups.append(sub.to_numpy(float))
                        imvigor_pheno_rows.append(dict(
                            scoring=scoring, signature=sig, phenotype=phen, n=len(sub),
                            median=float(sub.median()), q25=float(sub.quantile(0.25)), q75=float(sub.quantile(0.75)),
                        ))
                    kw_stat, kw_p = kruskal(*groups)
                    imvigor_pheno_rows[-1]["kruskal_p"] = float(kw_p)
                    imvigor_pheno_rows[-2]["kruskal_p"] = float(kw_p)
                    imvigor_pheno_rows[-3]["kruskal_p"] = float(kw_p)

        # 2) Response AUC across all 9 cohorts
        y_bin = df_eval["response_class"].to_numpy(int)
        for scoring in ["gsva", "pct"]:
            for sig in ["Fibroblast_S05", "Fibroblast_S03", "PanF_TBRS", "TLS_Bcell", "Neut_IFN15", "IFNg_6", "Ayers_GEP18"]:
                svec = df_eval[f"{sig}__{scoring}"].to_numpy(float)
                auc, lo, hi = auc_ci_boot(y_bin, svec, seed=20261207 + idx_s * 13 + len(sig))
                auc_rows.append(dict(
                    study=study, cancer_type=CANCER_TYPES[study], n=len(df_eval), responders=int(y_bin.sum()),
                    scoring=scoring, signature=sig, auc=auc, ci_low=lo, ci_high=hi,
                ))

        # 3) OS Cox PH across all 8 OS cohorts (both all_pre_os and response_evaluable)
        if df_pat["os_months"].notna().sum() >= 10:
            for scope_name, scope_df in [("all_pre_os", df_pat), ("response_evaluable", df_eval)]:
                for scoring in ["gsva", "pct"]:
                    for sig in ["Fibroblast_S05", "Fibroblast_S03", "PanF_TBRS", "TLS_Bcell"]:
                        col = f"{sig}__{scoring}"
                        res = a1.fit_cox(scope_df, [col])[col]
                        cox_rows.append(dict(
                            study=study, cancer_type=CANCER_TYPES[study],
                            scope=scope_name, scoring=scoring, signature=sig, **res,
                        ))

        # 4) Quick check on TLS / B-cell gene detection & dispersion (IMvigor210 vs melanoma vs others)
        # Note: Braun is log2 upper-quartile normalized (can be negative); all others are log2(1+TPM/FPKM/count)
        is_log2p1 = (study != "Braun")
        gene_det_ge1 = tls_sub.ge(1.0).mean(axis=1) if is_log2p1 else np.nan
        pat_frac_ge1 = tls_sub.ge(1.0).mean(axis=0) if is_log2p1 else pd.Series(np.nan, index=tls_sub.columns)
        pat_frac_gt0 = tls_sub.gt(0.0).mean(axis=0) if is_log2p1 else pd.Series(np.nan, index=tls_sub.columns)
        tls_mean_pat = tls_sub.mean(axis=0)
        tls_gsva = df_eval["TLS_Bcell__gsva"]
        tls_pct = df_eval["TLS_Bcell__pct"]
        # Pairwise gene correlation across TLS 9 genes
        tls_corr_mat = np.corrcoef(tls_sub.to_numpy(dtype=float))
        iu = np.triu_indices(len(tls_genes_present), 1)
        tls_mean_r = float(np.nanmean(tls_corr_mat[iu]))
        tls_rows.append(dict(
            study=study, cancer_type=CANCER_TYPES[study], n=len(df_eval),
            tls_genes_present=len(tls_genes_present),
            median_pat_frac_ge1=float(pat_frac_ge1.median()) if is_log2p1 else np.nan,
            q25_pat_frac_ge1=float(pat_frac_ge1.quantile(0.25)) if is_log2p1 else np.nan,
            q75_pat_frac_ge1=float(pat_frac_ge1.quantile(0.75)) if is_log2p1 else np.nan,
            frac_pats_all9_ge1=float((pat_frac_ge1 == 1.0).mean()) if is_log2p1 else np.nan,
            frac_pats_lt50pct_ge1=float((pat_frac_ge1 < 0.5).mean()) if is_log2p1 else np.nan,
            median_tls_mean_log2=float(tls_mean_pat.median()),
            iqr_tls_mean_log2=float(tls_mean_pat.quantile(0.75) - tls_mean_pat.quantile(0.25)),
            sd_tls_mean_log2=float(tls_mean_pat.std(ddof=1)),
            sd_tls_gsva=float(tls_gsva.std(ddof=1)),
            iqr_tls_gsva=float(tls_gsva.quantile(0.75) - tls_gsva.quantile(0.25)),
            median_tls_pct=float(tls_pct.median()),
            sd_tls_pct=float(tls_pct.std(ddof=1)),
            mean_pairwise_r=tls_mean_r,
            auc_gsva=float(roc_auc_score(y_bin, tls_gsva)),
            auc_pct=float(roc_auc_score(y_bin, tls_pct)),
        ))

    corr_df = pd.DataFrame(corr_rows)
    auc_df = pd.DataFrame(auc_rows)
    cox_df = pd.DataFrame(cox_rows)
    cov_df = pd.DataFrame(cov_rows)
    tls_df = pd.DataFrame(tls_rows)
    pheno_df = pd.DataFrame(imvigor_pheno_rows)

    # Meta-analyze OS Cox HRs across 8 cohorts
    cox_meta = []
    for (scope, scoring, sig), g in cox_df.groupby(["scope", "scoring", "signature"]):
        m = a1.reml_meta(g["log_hr"], g["var"])
        cox_meta.append(dict(
            scope=scope, scoring=scoring, signature=sig, k=m["k"],
            total_n=int(g["n"].sum()), total_events=int(g["events"].sum()),
            hr=np.exp(m["pooled"]), ci_low=np.exp(m["ci_low"]), ci_high=np.exp(m["ci_high"]),
            pi_low=np.exp(m["pi_low"]), pi_high=np.exp(m["pi_high"]),
            p_value=m["p_value"], tau2=m["tau2"],
        ))
    cox_meta_df = pd.DataFrame(cox_meta)

    # Save detailed tables
    corr_df.to_csv(OUT / "module3_correlations_9cohorts.tsv", sep="\t", index=False)
    auc_df.to_csv(OUT / "module3_response_auc_9cohorts.tsv", sep="\t", index=False)
    cox_df.to_csv(OUT / "module3_os_cox_8cohorts.tsv", sep="\t", index=False)
    cox_meta_df.to_csv(OUT / "module3_os_cox_meta.tsv", sep="\t", index=False)
    cov_df.to_csv(OUT / "module3_gene_coverage.tsv", sep="\t", index=False)
    tls_df.to_csv(OUT / "module3_tls_bcell_quickcheck.tsv", sep="\t", index=False)
    pheno_df.to_csv(OUT / "module3_imvigor210_phenotype.tsv", sep="\t", index=False)

    # Build primary compact deliverable table: module3_clinical_bulk_fibro.tsv
    # One row per (study x scoring) comparing Fibroblast_S05 vs Fibroblast_S03 side-by-side
    main_rows = []
    for scoring in ["gsva", "pct"]:
        for study in STUDIES:
            c_sub = corr_df[(corr_df.study == study) & (corr_df.scoring == scoring)]
            a_sub = auc_df[(auc_df.study == study) & (auc_df.scoring == scoring)].set_index("signature")
            x_sub = cox_df[(cox_df.study == study) & (cox_df.scoring == scoring) & (cox_df.scope == "all_pre_os")].set_index("signature")

            def get_r(fsig, comp):
                m = c_sub[(c_sub.focus_sig == fsig) & (c_sub.comparator == comp)]
                return float(m["rho"].iloc[0]) if len(m) else np.nan

            main_rows.append(dict(
                study=study,
                cancer_type=CANCER_TYPES[study],
                n_resp_eval=int(a_sub.loc["Fibroblast_S05", "n"]),
                scoring=scoring,
                rho_S05_vs_S03=get_r("Fibroblast_S05", "Fibroblast_S03"),
                rho_S05_vs_PanFTBRS=get_r("Fibroblast_S05", "PanF_TBRS"),
                rho_S03_vs_PanFTBRS=get_r("Fibroblast_S03", "PanF_TBRS"),
                rho_S05_vs_Epi4=get_r("Fibroblast_S05", "Epi_4gene_mean_log2"),
                rho_S03_vs_Epi4=get_r("Fibroblast_S03", "Epi_4gene_mean_log2"),
                rho_S05_vs_Mel4=get_r("Fibroblast_S05", "Mel_4gene_mean_log2"),
                rho_S03_vs_Mel4=get_r("Fibroblast_S03", "Mel_4gene_mean_log2"),
                rho_S05_vs_WES_purity=get_r("Fibroblast_S05", "WES_tumor_purity_all_pretreatment"),
                rho_S03_vs_WES_purity=get_r("Fibroblast_S03", "WES_tumor_purity_all_pretreatment"),
                auc_S05=float(a_sub.loc["Fibroblast_S05", "auc"]),
                auc_S03=float(a_sub.loc["Fibroblast_S03", "auc"]),
                auc_PanFTBRS=float(a_sub.loc["PanF_TBRS", "auc"]),
                os_hr_S05=float(x_sub.loc["Fibroblast_S05", "hr"]) if "Fibroblast_S05" in x_sub.index else np.nan,
                os_p_S05=float(x_sub.loc["Fibroblast_S05", "p_value"]) if "Fibroblast_S05" in x_sub.index else np.nan,
                os_hr_S03=float(x_sub.loc["Fibroblast_S03", "hr"]) if "Fibroblast_S03" in x_sub.index else np.nan,
                os_p_S03=float(x_sub.loc["Fibroblast_S03", "p_value"]) if "Fibroblast_S03" in x_sub.index else np.nan,
            ))
    main_df = pd.DataFrame(main_rows)
    main_df.to_csv(OUT / "module3_clinical_bulk_fibro.tsv", sep="\t", index=False)

    # Print crisp summaries
    print("\n=== MODULE 3 GENE COVERAGE (Fibroblast S05 / S03 / Pan-F-TBRS / TLS) ===")
    print(cov_df[cov_df.signature.isin(["Fibroblast_S05", "Fibroblast_S03", "PanF_TBRS", "TLS_Bcell"])].pivot(
        index="study", columns="signature", values="present"
    ).loc[STUDIES].to_string())

    for sc in ["gsva", "pct"]:
        sub = main_df[main_df.scoring == sc].set_index("study").loc[STUDIES]
        print(f"\n=== MODULE 3 MAIN TABLE [{sc.upper()}] (9 PRETREATMENT COHORTS) ===")
        cols_show = ["cancer_type", "n_resp_eval", "rho_S05_vs_S03", "rho_S05_vs_PanFTBRS", "rho_S03_vs_PanFTBRS",
                     "rho_S05_vs_Epi4", "rho_S03_vs_Epi4", "auc_S05", "auc_S03", "os_hr_S05", "os_hr_S03"]
        print(sub[cols_show].round(3).to_string())
        print("  Medians across 9 cohorts:")
        print(sub[["rho_S05_vs_S03", "rho_S05_vs_PanFTBRS", "rho_S03_vs_PanFTBRS",
                   "rho_S05_vs_Epi4", "rho_S03_vs_Epi4", "auc_S05", "auc_S03"]].median().round(3).to_string())
        print("  Medians in 3 Carcinoma cohorts (Mariathasan, Braun, Kim):")
        print(sub.loc[["Mariathasan", "Braun", "Kim"], ["rho_S05_vs_S03", "rho_S05_vs_Epi4", "rho_S03_vs_Epi4", "auc_S05", "auc_S03"]].median().round(3).to_string())

    print("\n=== BRAUN WES TUMOR PURITY CORRELATIONS ===")
    bp = corr_df[(corr_df.study == "Braun") & (corr_df.comparator.str.startswith("WES_tumor_purity"))]
    print(bp[["scoring", "focus_sig", "comparator", "n", "rho", "ci_low", "ci_high", "p_value"]].round(4).to_string(index=False))

    print("\n=== IMVIGOR210 IMMUNE PHENOTYPE (DESERT / EXCLUDED / INFLAMED) ===")
    print(pheno_df.round(4).to_string(index=False))

    print("\n=== OS COX META-ANALYSIS (8 COHORTS, REML-HK) ===")
    print(cox_meta_df.round(4).to_string(index=False))

    print("\n=== TLS / B-CELL QUICK CHECK (IMvigor210 vs MELANOMA vs OTHERS) ===")
    print(tls_df[["study", "cancer_type", "n", "tls_genes_present", "median_pat_frac_ge1",
                  "frac_pats_all9_ge1", "frac_pats_lt50pct_ge1", "median_tls_mean_log2",
                  "sd_tls_mean_log2", "sd_tls_gsva", "mean_pairwise_r", "auc_gsva"]].round(3).to_string(index=False))

    # Plot Module 3 comparison figure
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 5.0), dpi=220)
    c_s05, c_s03, c_tbrs = "#C83E37", "#2B6CB0", "#2F855A"

    # Panel A: Braun WES Tumor Purity scatter (S05 vs S03 midrank pct & GSVA)
    ax = axes[0]
    bd = braun_scatter_df.copy()
    x_pur = bd["purity"].to_numpy(float)
    y_s05 = bd["Fibroblast_S05__pct"].to_numpy(float)
    y_s03 = bd["Fibroblast_S03__pct"].to_numpy(float)
    ax.scatter(x_pur, y_s05, color=c_s05, alpha=0.55, s=22, label=f"Fibroblast S05 (ρ={spearmanr(x_pur, y_s05).statistic:+.2f})")
    ax.scatter(x_pur, y_s03, color=c_s03, alpha=0.55, s=22, marker="s", label=f"Fibroblast S03 (ρ={spearmanr(x_pur, y_s03).statistic:+.2f})")
    # Linear trend lines for visual clarity
    for yv, col in [(y_s05, c_s05), (y_s03, c_s03)]:
        m, b = np.polyfit(x_pur, yv, 1)
        xs = np.linspace(x_pur.min(), x_pur.max(), 50)
        ax.plot(xs, m * xs + b, color=col, lw=2.0)
    ax.set_xlabel("WES Tumor Purity (Braun ccRCC, n = " + str(len(bd)) + ")", fontsize=9.5)
    ax.set_ylabel("Within-specimen midrank percentile", fontsize=9.5)
    ax.set_title("A. Direct WES Tumor Purity Reversal\n(S05 Positive vs S03 Negative)", fontsize=10, fontweight="bold")
    ax.legend(frameon=False, fontsize=8.5, loc="best")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(ls="--", alpha=0.3)

    # Panel B: 9-Cohort correlation heatmap / bar comparison (midrank pct): rho(S05, S03), rho(S05, Epi4), rho(S03, Epi4)
    ax = axes[1]
    sub_pct = main_df[main_df.scoring == "pct"].set_index("study").loc[STUDIES]
    y_pos = np.arange(len(STUDIES))
    h = 0.26
    ax.barh(y_pos - h, sub_pct["rho_S05_vs_S03"], height=h, color="#7A3E9D", alpha=0.85, label="ρ(S05, S03)")
    ax.barh(y_pos, sub_pct["rho_S05_vs_Epi4"], height=h, color=c_s05, alpha=0.85, label="ρ(S05, Epithelial 4-gene)")
    ax.barh(y_pos + h, sub_pct["rho_S03_vs_Epi4"], height=h, color=c_s03, alpha=0.85, label="ρ(S03, Epithelial 4-gene)")
    ax.axvline(0, color="black", lw=1.0)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"{s}\n({CANCER_TYPES[s].split()[0]})" for s in STUDIES], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(-0.85, 0.85)
    ax.set_xlabel("Spearman ρ (within-specimen midrank percentile)", fontsize=9)
    ax.set_title("B. 9 Clinical Bulk Cohorts\nStroma Decoupling & Epithelial Alignment", fontsize=10, fontweight="bold")
    ax.legend(frameon=False, fontsize=7.5, loc="lower left")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", ls="--", alpha=0.3)

    # Panel C: Clinical OS HR divergence (8 cohorts + pooled REML) & Response AUC
    ax = axes[2]
    cox_sub = cox_df[(cox_df.scope == "all_pre_os") & (cox_df.scoring == "gsva")]
    os_studies = [s for s in STUDIES if s != "Kim"]
    y_p = np.arange(len(os_studies) + 1)
    for offset, sig, col, lbl in [(-0.16, "Fibroblast_S05", c_s05, "Fibroblast S05 (GSVA)"),
                                  (0.16, "Fibroblast_S03", c_s03, "Fibroblast S03 (GSVA)")]:
        ss = cox_sub[cox_sub.signature == sig].set_index("study").loc[os_studies]
        hrs = ss["hr"].to_numpy()
        los = ss["ci_low"].to_numpy()
        his = ss["ci_high"].to_numpy()
        ax.errorbar(hrs, y_p[:-1] + offset, xerr=[hrs - los, his - hrs], fmt="o", color=col, ms=4.5, lw=1.2, capsize=2, label=lbl)
        # Meta diamond
        mm = cox_meta_df[(cox_meta_df.scope == "all_pre_os") & (cox_meta_df.scoring == "gsva") & (cox_meta_df.signature == sig)].iloc[0]
        ax.errorbar([mm["hr"]], [y_p[-1] + offset], xerr=[[mm["hr"] - mm["ci_low"]], [mm["ci_high"] - mm["hr"]]],
                    fmt="D", color=col, ms=6.5, lw=2.0, capsize=3)
    ax.axvline(1.0, color="black", ls="--", lw=1.0)
    ax.set_xscale("log")
    ax.set_yticks(y_p)
    ax.set_yticklabels(os_studies + ["Pooled REML"], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("Overall Survival Hazard Ratio per +1 SD (log scale)", fontsize=9)
    ax.set_title("C. Clinical Prognostic Divergence (8 OS Cohorts)\nHR < 1 Protective vs HR > 1 Adverse", fontsize=10, fontweight="bold")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", ls="--", alpha=0.3)

    plt.tight_layout()
    fig.savefig(OUT / "module3_clinical_bulk_fibro.png", dpi=220)
    plt.close(fig)
    print(f"\nSaved Module 3 outputs to {OUT}", flush=True)


if __name__ == "__main__":
    main()
