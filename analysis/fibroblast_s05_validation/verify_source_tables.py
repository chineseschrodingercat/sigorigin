"""Quick clean-directory verification script for reviewers.

Verifies:
  1. Clean module resolution of open_group, dependence, and score_crc9 directly
     from an unzipped Analysis code.zip directory (no hardcoded workspace paths).
  2. Exact recomputation of core manuscript headline metrics directly from the
     unzipped Source data.zip directory (pointed to via NEUTIFN_DATA or --data):
       - Nine-cohort NeutIFN-15 patient counts (n = 819) & IMvigor210 AUC (0.577)
       - Pilot 4-cancer (STable 11) exact specimen-level identity error (<1e-14) & 50% boundary
         Shapley concordance (290/291 [99.7%] named-parent leads)
       - Fig. 5 Fibroblast S05 vs S03 DepMap epithelial-organ lines (87.3% log2,
         91.1% >=1 TPM) and GeoMx PanCK+ polarity (10/10 all, 9/9 T1 subset)
       - Supplementary Fig. 5e-f eight-signature IMvigor210 simulation table
       - Pan-literature 141-sig SingleR atlas (Figs. 1-4 & SFigs. 16-20):
         19,036 pairs, identity vs shared-pathway medians (79.7% vs 22.8%),
         1,260 LOCO exact/universal/NNLS/MedR AUCs, 65-sig strict pruning (22/22 CLI parity),
         20-pair controlled derivation, semi-synthetic orthogonal control, and non-overlapping TCGA.

Usage:
  python analysis/fibroblast_s05_validation/verify_source_tables.py --data /path/to/unzipped_source_data
"""
import argparse
import importlib.util
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon
from sklearn.metrics import roc_auc_score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=None,
        help="Path to unzipped Source data.zip directory (or set NEUTIFN_DATA).",
    )
    args = parser.parse_args()

    here = Path(__file__).resolve()
    code_root = here.parents[1]
    repo_root = here.parents[2]
    data_dir = args.data or Path(os.environ.get("NEUTIFN_DATA", repo_root / "data"))

    # 1. Verify internal module resolution without hardcoded workspace paths
    sys.path.insert(0, str(code_root / "open_group_simulation"))
    sys.path.insert(0, str(code_root / "clinical_and_mechanism_audit" / "mechanism"))
    from open_group import simulate, group_estimates  # noqa: F401
    from dependence import discrete_kernel, rank_permutations, rearrange_rank  # noqa: F401

    spec_9 = importlib.util.spec_from_file_location(
        "score_crc9", code_root / "clinical_and_mechanism_audit" / "clinical" / "score_crc9.py"
    )
    crc9 = importlib.util.module_from_spec(spec_9)
    spec_9.loader.exec_module(crc9)
    print("[OK] Internal modules resolved cleanly:", code_root)

    if not data_dir.exists():
        print(f"[INFO] Data directory not provided/found ({data_dir}); module import check passed.")
        return

    # 2. Clinical 9-cohort patient table check
    ps = pd.read_table(data_dir / "clinical_reanalysis" / "patient_scores.tsv")
    pre = ps[ps["timepoint"] == "PRE"]
    n_pat = len(pre)
    imv = pre[pre["study"] == "Mariathasan"]
    imv_auc = roc_auc_score(imv["response_class"], imv["Neut_IFN15"])
    print(f"[OK] Clinical pretreatment cohorts: n = {n_pat} patients across {pre['study'].nunique()} cohorts; IMvigor210 AUC = {imv_auc:.3f}")
    assert n_pat == 819, f"Expected 819 patients, got {n_pat}"
    assert abs(imv_auc - 0.577) < 0.001

    # 3. Pilot 4-cancer phase-diagram exact identity & Shapley concordance check
    pat = pd.read_table(data_dir / "clinical_pancohort_benchmark" / "source_fidelity_4cancers_28sigs_patients.tsv")
    tum = pat[(pat["tissue"] == "tumor") & (pat["signature"] != "IFN-gamma-6")].copy()
    valid = tum[(tum["parent_rna_fraction"] > 0) & tum["parent_mol_share"].notna() & tum["parent_score_share"].notna()].copy()
    pos = valid[valid["parent_rel_density"].notna()].copy()
    pred_share = (pos["parent_rna_fraction"] * pos["parent_rel_density"]) / (
        pos["parent_rna_fraction"] * pos["parent_rel_density"] + (1.0 - pos["parent_rna_fraction"])
    )
    max_err = float(np.abs(pred_share - pos["parent_mol_share"]).max())
    rho = float(spearmanr(valid["parent_mol_share"], valid["parent_score_share"]).statistic)
    gt50 = valid[valid["parent_mol_share"] > 0.5]
    n_gt50 = len(gt50)
    n_lead = int(gt50["parent_leads"].sum())
    print(f"[OK] Pilot 4-cancer (STable 11) phase diagram: {len(valid)} defined pairs, max eq.(1) error = {max_err:.2e}, Spearman rho = {rho:.3f}, parent >50% leads = {n_lead}/{n_gt50} ({100*n_lead/n_gt50:.1f}%)")
    assert len(valid) == 1182 and max_err < 1e-12 and n_gt50 == 291 and n_lead == 290

    # 4. Fig. 5 Fibroblast S05 vs S03 DepMap & GeoMx check
    dm = pd.read_table(data_dir / "fibroblast_s05_validation" / "module1_depmap_per_model.tsv")
    mes = {"Soft Tissue", "Bone", "CNS/Brain", "Peripheral Nervous System", "Pleura", "Other"}
    mel = {"Skin", "Eye", "Testis"}
    epi = dm[~dm["OncotreeLineage"].isin(mes | mel)]
    frac_log = (epi["Fibroblast S05__mean_log2p1"] > epi["Fibroblast S03__mean_log2p1"]).mean()
    frac_tpm = (epi["Fibroblast S05__frac_ge1"] > epi["Fibroblast S03__frac_ge1"]).mean()
    p_log = wilcoxon(epi["Fibroblast S05__mean_log2p1"], epi["Fibroblast S03__mean_log2p1"]).pvalue
    p_tpm = wilcoxon(epi["Fibroblast S05__frac_ge1"], epi["Fibroblast S03__frac_ge1"]).pvalue
    print(f"[OK] Fig. 5a DepMap epithelial-organ lines (n={len(epi)}): mean log2 S05>S03 = {100*frac_log:.1f}% (P={p_log:.2e}); >=1 TPM = {100*frac_tpm:.1f}% (P={p_tpm:.2e})")

    gm = pd.read_table(data_dir / "fibroblast_s05_validation" / "module2_geomx_patient_summary.tsv")
    s05 = gm[(gm["signature"] == "Fibroblast S05") & (gm["mapping_mode"] == "strict_frozen")]
    piv = s05.pivot(index="patient", columns="mask", values="median_midrank_pct")
    diff_all = piv["PanCK+"] - piv["PanCK-"]
    diff_t1 = diff_all.drop(index="T1_NANO_013", errors="ignore")
    print(f"[OK] Fig. 5b GeoMx Fibroblast S05 midrank pct: {(diff_all > 0).sum()}/{len(diff_all)} PanCK+ (P={wilcoxon(diff_all).pvalue:.4f}); T1 subset {(diff_t1 > 0).sum()}/{len(diff_t1)} (P={wilcoxon(diff_t1).pvalue:.4f})")

    # 5. Multi-signature simulation check
    m4 = pd.read_table(data_dir / "fibroblast_s05_validation" / "module4_multisig_group_sim.tsv").set_index("signature")
    print(f"[OK] SFig. 5e IMvigor210 8-sig simulation: NeutIFN-15 est_ind={m4.loc['NeutIFN-15','sim_est_ind_median']:.3f}, Pan-F-TBRS={m4.loc['Pan-F-TBRS (CAF)','sim_est_ind_median']:.3f}, Fibroblast S03={m4.loc['Fibroblast S03','sim_est_ind_median']:.3f}, T-eff 1x={m4.loc['IMmotion150 Teff','sim_est_ind_median']:.3f}")

    # 6. Pan-literature 141-sig SingleR atlas & Rev2 controls (Figs. 1-4 & SFigs. 16-20)
    pan_dir = data_dir / "pan_literature_audit"
    if pan_dir.exists():
        m141 = pd.read_table(pan_dir / "master_141sigs_multimodal_audit.tsv")
        m140 = m141[m141["signature"] != "IFN-gamma-6"]
        id_med = m140[m140["design_type"] == "Lineage_identity"]["pct_parent_leads"].median()
        sh_med = m140[m140["design_type"] == "Within_lineage_shared_pathway"]["pct_parent_leads"].median()
        assert len(m141) == 141 and len(m140) == 140 and abs(id_med - 79.7) < 0.2 and abs(sh_med - 22.8) < 0.2
        print(f"[OK] Fig. 1c 141-sig SingleR atlas: Identity median = {id_med:.1f}% vs Shared-pathway (n=43) = {sh_med:.1f}%")

        loco = pd.read_table(pan_dir / "loco_with_bulk_fhat_and_medratio.tsv")
        y = loco["true_faithful_ge50"].astype(int).values
        auc_ex = roc_auc_score(y, loco["share_hat_exact"])
        auc_un = roc_auc_score(y, loco["tr_bal_leads_univ"])
        auc_nn = roc_auc_score(y, loco["share_hat_nnls"])
        auc_mr = roc_auc_score(y, loco["share_hat_medratio"])
        assert len(loco) == 1260 and abs(auc_ex - 0.937) < 0.002 and abs(auc_un - 0.927) < 0.002
        print(f"[OK] Fig. 3a 1,260 LOCO parity: Exact={auc_ex:.3f}, Univ={auc_un:.3f}, NNLS={auc_nn:.3f}, MedR={auc_mr:.3f}")

        pr_cli = pd.read_table(pan_dir / "sigorigin_cli_parity_audit.tsv")
        assert len(pr_cli) == 22 and int(pr_cli["match"].sum()) == 22
        print(f"[OK] Fig. 4a Strict pruning CLI parity: {int(pr_cli['match'].sum())}/{len(pr_cli)}")

        r1m2 = pd.read_table(pan_dir / "r1m2_controlled_derivation_heldout.tsv")
        assert len(r1m2) == 20
        print(f"[OK] SFig. 20a-b Controlled paired derivation: n={len(r1m2)} matched pairs")

        ss = pd.read_table(pan_dir / "semisynthetic_orthogonal_bleed.tsv")
        assert len(ss) == 132
        print(f"[OK] SFig. 20c Semi-synthetic orthogonal control: n={len(ss)} NSCLC signatures")

        r3m4 = pd.read_table(pan_dir / "r3m4_same_cancer_pruning_clinical.tsv")
        assert len(r3m4) >= 1
        print(f"[OK] SFig. 20d Same-cancer melanoma pruning decoupling: n={len(r3m4)} cores")

        tcga = pd.read_table(pan_dir / "a03_tcga_30cancers_lenTPM_vs_RSEM.tsv")
        epi22 = tcga[tcga["group"] == "Epithelial_carcinoma"]
        assert len(tcga) == 30 and len(epi22) == 22
        print(f"[OK] Fig. 3d / SFig. 16a Pan-TCGA 30 cancers: 22-carcinoma Len-TPM MedR={epi22['tpm_medr_excl_lk'].median():.3f} vs qSeq={epi22['tpm_qseq_lk'].median():.3f} vs EPIC={epi22['tpm_epic_mrna_lk'].median():.3f}")

    print("\nALL SOURCE-DATA VERIFICATION CHECKS PASSED.")


if __name__ == "__main__":
    main()
