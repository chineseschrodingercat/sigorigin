"""Analysis 3: 24-signature Source-Fidelity quantitative law (abundance x enrichment
phase diagram), 7-lineage concordance (NeutIFN-15 vs ISG.RS vs lineage-restricted
controls), and GeoMx PanCK+ vs PanCK- quantitative expression analysis.
"""
from pathlib import Path
from math import comb
import os
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr, wilcoxon

ROOT = Path(os.environ.get("NEUTIFN_ROOT", Path(__file__).resolve().parents[2]))
DATA = Path(os.environ.get("NEUTIFN_DATA", ROOT / "data"))
OUT = DATA / "clinical_pancohort_benchmark"
OUT.mkdir(parents=True, exist_ok=True)

LINEAGES = ["Neutrophil", "myeloid", "epithelial", "T_NK", "B", "stroma", "other"]


def shapley_shares(counts, indices):
    target = counts[:, indices]
    keep = np.ones(counts.shape[1], dtype=bool)
    keep[indices] = False
    background = np.sort(counts[:, keep].sum(axis=0))
    n = len(counts)
    masks = (np.arange(2**n)[:, None] & (1 << np.arange(n))) != 0
    values = masks @ target
    scores = (len(indices) + 1 + np.searchsorted(background, values, "left")
              + np.searchsorted(background, values, "right")).mean(axis=1) / (2 * counts.shape[1])
    parts = []
    for i in range(n):
        ix = np.flatnonzero(~masks[:, i])
        weights = [1 / (n * comb(n - 1, k)) for k in masks[ix].sum(axis=1)]
        parts.append(np.dot(weights, scores[ix | (1 << i)] - scores[ix]))
    parts = np.asarray(parts)
    return parts / parts.sum()


def run_source_fidelity():
    npz_candidates = [
        DATA / "clinical_and_mechanism_audit/replay_inputs/lineage_profiles.npz",
        ROOT / "archive/original_layout/phase3/score_bridge/lineage_profiles.npz",
    ]
    npz_path = next((p for p in npz_candidates if p.exists()), None)
    assert npz_path is not None, f"Missing lineage_profiles.npz in {npz_candidates}"
    npz = np.load(npz_path)
    gene_index = pd.Index(npz["genes"])
    keys = pd.DataFrame(npz["keys"], columns=["cohort", "patient", "tissue", "lineage"])
    counts_all = npz["counts"]

    # Load all 24 signature memberships from Supplementary Data 1.xlsx
    m1 = pd.read_excel(ROOT / "manuscript/Supplementary Data 1.xlsx", sheet_name="Marker membership")
    m2 = pd.read_excel(ROOT / "manuscript/Supplementary Data 1.xlsx", sheet_name="ICI membership")

    parent_map = {
        "NeutIFN-15": ("Neutrophil", "Pathway-state (IFN)"),
        "Neutrophil abundance": ("Neutrophil", "Lineage-identity"),
        "ISG.RS": ("epithelial", "Pathway-state (IFN)"),
        "IFN-gamma-6": ("myeloid", "Pathway-state (IFN)"),
        "IMmotion150 Teff": ("T_NK", "Lineage-identity"),
        "IMmotion150 Angio": ("stroma", "Lineage-identity"),
        "IMmotion150 Myeloid": ("myeloid", "Pathway-state (Inflamm.)"),
    }
    sigs = {}
    for sig, g in m1.groupby("signature", sort=False):
        sigs[sig] = g["gene"].tolist()
        if sig not in parent_map:
            ap = g["annotated_parent"].iloc[0]
            if "Fibroblast" in sig or ap == "stroma":
                parent_map[sig] = ("stroma", "EcoTyper state")
            elif "Monocyte" in sig or ap == "myeloid":
                parent_map[sig] = ("myeloid", "EcoTyper state")
            else:
                parent_map[sig] = (ap, "Other")
    for sig, g in m2.groupby("signature", sort=False):
        sigs[sig] = g["gene"].tolist()

    assert len(sigs) == 24, f"Expected 24 signatures, got {len(sigs)}"

    rows = []
    phase_rows = []

    # Precompute sample matrices for blood and tumor
    samples = {}
    for (co, pat, tis), grp in keys[keys.tissue.isin(["blood", "tumor"])].groupby(["cohort", "patient", "tissue"]):
        mat = pd.DataFrame(counts_all[grp.index], index=grp.lineage).reindex(LINEAGES, fill_value=0).to_numpy(dtype=float)
        tot_umi = mat.sum(axis=1)  # per lineage total UMIs across 15,530 shared genes
        samples[(co, pat, tis)] = (mat, tot_umi)

    for sig, genes in sigs.items():
        ix = gene_index.get_indexer(genes)
        ix = ix[ix >= 0]
        named_parent, sig_class = parent_map[sig]
        p_idx = LINEAGES.index(named_parent)

        for (co, pat, tis), (mat, tot_umi) in samples.items():
            mol = mat[:, ix].sum(axis=1)
            sh = shapley_shares(mat, ix)
            tot_mol = mol.sum()
            tot_rna = tot_umi.sum()
            winner_idx = int(np.argmax(sh))

            for l_i, lin in enumerate(LINEAGES):
                f_c = tot_umi[l_i] / tot_rna
                m_c = mol[l_i] / tot_mol
                # Density ratio R_c = (mol_c / umi_c) / (mol_-c / umi_-c)
                if tot_umi[l_i] > 0 and (tot_mol - mol[l_i]) > 0 and (tot_rna - tot_umi[l_i]) > 0:
                    d_c = mol[l_i] / tot_umi[l_i]
                    d_other = (tot_mol - mol[l_i]) / (tot_rna - tot_umi[l_i])
                    r_c = d_c / d_other
                    # Verify exact algebraic identity: m_c == f_c * r_c / (f_c * r_c + 1 - f_c)
                    pred_m = (f_c * r_c) / (f_c * r_c + (1.0 - f_c))
                    assert np.isclose(m_c, pred_m, atol=1e-10)
                else:
                    r_c = np.nan
                rows.append(dict(
                    signature=sig, sig_class=sig_class, named_parent=named_parent,
                    cohort=co, patient=pat, tissue=tis, lineage=lin,
                    n_genes_avail=len(ix), rna_fraction=f_c,
                    mol_share=m_c, score_share=sh[l_i], rel_density=r_c,
                    is_leader=(l_i == winner_idx), is_named_parent=(l_i == p_idx)
                ))

            # Named-parent summary record for phase diagram (in tumors and blood)
            f_p = tot_umi[p_idx] / tot_rna
            m_p = mol[p_idx] / tot_mol
            s_p = sh[p_idx]
            d_p = mol[p_idx] / tot_umi[p_idx] if tot_umi[p_idx] > 0 else np.nan
            d_rest = (tot_mol - mol[p_idx]) / (tot_rna - tot_umi[p_idx]) if (tot_rna - tot_umi[p_idx]) > 0 else np.nan
            r_p = d_p / d_rest if (d_rest and d_rest > 0) else np.nan
            req_r_50 = (1.0 - f_p) / f_p if f_p > 0 else np.nan
            phase_rows.append(dict(
                signature=sig, sig_class=sig_class, named_parent=named_parent,
                cohort=co, patient=pat, tissue=tis,
                parent_rna_fraction=f_p, parent_rel_density=r_p,
                required_density_for_50pct=req_r_50,
                fidelity_ratio=r_p / req_r_50 if (req_r_50 and req_r_50 > 0) else np.nan,
                parent_mol_share=m_p, parent_score_share=s_p,
                parent_leads=(winner_idx == p_idx),
                leading_lineage=LINEAGES[winner_idx],
            ))

    df_all = pd.DataFrame(rows)
    df_phase = pd.DataFrame(phase_rows)

    # Cohort-level summary for all 24 signatures
    sum_24 = df_all.groupby(["signature", "sig_class", "named_parent", "cohort", "tissue", "lineage"], sort=False).agg(
        patients=("patient", "size"),
        leads=("is_leader", "sum"),
        median_score_share=("score_share", "median"),
        median_mol_share=("mol_share", "median"),
        median_rna_fraction=("rna_fraction", "median"),
        median_rel_density=("rel_density", "median"),
    ).reset_index()

    phase_sum = df_phase.groupby(["signature", "sig_class", "named_parent", "cohort", "tissue"], sort=False).agg(
        patients=("patient", "size"),
        parent_leads=("parent_leads", "sum"),
        median_rna_frac=("parent_rna_fraction", "median"),
        median_rel_density=("parent_rel_density", "median"),
        median_req_density_50=("required_density_for_50pct", "median"),
        median_mol_share=("parent_mol_share", "median"),
        median_score_share=("parent_score_share", "median"),
    ).reset_index()

    df_all.to_csv(OUT / "source_fidelity_24sigs_patient_lineage.tsv", sep="\t", index=False)
    sum_24.to_csv(OUT / "source_fidelity_24sigs_summary.tsv", sep="\t", index=False)
    df_phase.to_csv(OUT / "source_fidelity_phase_patients.tsv", sep="\t", index=False)
    phase_sum.to_csv(OUT / "source_fidelity_phase_summary.tsv", sep="\t", index=False)

    print("=== SOURCE-FIDELITY PHASE SUMMARY (TUMOR, ALL 24 SIGNATURES) ===")
    t_sub = phase_sum.query("tissue == 'tumor'").sort_values(["cohort", "median_score_share"], ascending=[True, False])
    print(t_sub[["cohort", "signature", "named_parent", "median_rna_frac", "median_rel_density", "median_req_density_50", "median_mol_share", "median_score_share", "parent_leads"]].round(3).to_string(index=False))

    # Quantify 7-lineage concordance between NeutIFN-15 and ISG.RS vs Neutrophil abundance
    print("\n=== 7-LINEAGE PROFILE CORRELATION (NeutIFN-15 vs ISG.RS vs IFN-gamma-6 vs Neutrophil abundance) ===")
    for co in ["CRC", "NSCLC"]:
        sub = sum_24.query("cohort == @co and tissue == 'tumor'").pivot(index="lineage", columns="signature", values="median_score_share").loc[LINEAGES]
        for comp in ["ISG.RS", "IFN-gamma-6", "Neutrophil abundance", "IMmotion150 Teff"]:
            r_val = spearmanr(sub["NeutIFN-15"], sub[comp]).statistic
            p_val = np.corrcoef(sub["NeutIFN-15"], sub[comp])[0, 1]
            print(f"  {co:5s} tumor 7-lineage score shares: NeutIFN-15 vs {comp:22s} -> Pearson r={p_val:.3f}, Spearman rho={r_val:.3f}")
        print(sub[["NeutIFN-15", "ISG.RS", "IFN-gamma-6", "Neutrophil abundance", "IMmotion150 Teff"]].mul(100).round(1).to_string())

    # Blood vs Tumor NeutIFN-15 phase coordinates
    print("\n=== NeutIFN-15 & Neutrophil abundance BLOOD vs TUMOR PHASE COORDINATES ===")
    print(phase_sum.query("signature in ['NeutIFN-15', 'Neutrophil abundance']").round(3).to_string(index=False))


def run_geomx_quantitative():
    reg = pd.read_table(ROOT / "data/spatial_validation/results/geomx_regions.tsv")
    gene_reg = pd.read_table(ROOT / "data/spatial_validation/results/geomx_gene_region.tsv")
    ps = pd.read_table(ROOT / "data/spatial_validation/results/geomx_patient_summary.tsv")

    # Compute mean log2(1 + q3) across the 15 genes per segment (ROI x mask)
    seg_mean = gene_reg.groupby(["patient", "region", "mask", "dcc"], as_index=False).agg(
        mean_log2_q3=("q3", lambda s: float(np.mean(np.log2(1.0 + s)))),
        median_q3=("q3", "median"),
        sum_q3=("q3", "sum"),
        n_above_loq=("above_LOQ", "sum"),
    )
    seg_all = reg.merge(seg_mean, on=["patient", "region", "mask", "dcc"], validate="one_to_one")
    seg_all.to_csv(OUT / "geomx_segment_quantitative.tsv", sep="\t", index=False)

    # Patient-level paired summary (PanCK+ vs PanCK-)
    pat_mask = seg_all.groupby(["patient", "mask"], as_index=False).agg(
        n_segments=("dcc", "size"),
        median_mean_log2_q3=("mean_log2_q3", "median"),
        mean_mean_log2_q3=("mean_log2_q3", "mean"),
        median_sum_q3=("sum_q3", "median"),
        median_genes_above_loq=("n_above_loq", "median"),
        frac_all15_segments=("n_above_loq", lambda s: float((s == 15).mean())),
    )
    pat_mask = pat_mask.merge(ps[["patient", "mask", "genes_detected_in_at_least_one_region", "all15_positive_regions"]], on=["patient", "mask"], how="left")
    pat_mask.to_csv(OUT / "geomx_patient_quantitative.tsv", sep="\t", index=False)

    piv = pat_mask.pivot(index="patient", columns="mask", values="median_mean_log2_q3")
    diff = piv["PanCK+"] - piv["PanCK-"]
    w_stat, w_p = wilcoxon(piv["PanCK+"], piv["PanCK-"])
    print("\n=== GEOMX QUANTITATIVE PanCK+ vs PanCK- (10 CRC PATIENTS) ===")
    print(pat_mask.round(3).to_string(index=False))
    print(f"PanCK+ median mean_log2_q3 = {piv['PanCK+'].median():.3f} (IQR {piv['PanCK+'].quantile(0.25):.3f}-{piv['PanCK+'].quantile(0.75):.3f})")
    print(f"PanCK- median mean_log2_q3 = {piv['PanCK-'].median():.3f} (IQR {piv['PanCK-'].quantile(0.25):.3f}-{piv['PanCK-'].quantile(0.75):.3f})")
    print(f"Paired diff (PanCK+ minus PanCK-): median = {diff.median():.3f}, PanCK+ > PanCK- in {(diff > 0).sum()}/10, Wilcoxon P = {w_p:.4f}")
    # Also total segment counts
    print("Total segments:", seg_all.groupby("mask").size().to_dict(), "| all-15 segments:", seg_all.groupby("mask").apply(lambda g: int((g["n_above_loq"] == 15).sum())).to_dict())


if __name__ == "__main__":
    run_source_fidelity()
    run_geomx_quantitative()
