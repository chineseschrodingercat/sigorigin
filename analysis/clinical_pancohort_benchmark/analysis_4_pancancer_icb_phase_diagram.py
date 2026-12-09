"""Analysis 4: Expanded 4-cancer (CRC n=11, NSCLC n=5, Melanoma n=22, Urothelial/Bladder n=8;
total 46 tumors) x 28-signature Source-Fidelity Phase Diagram adding 4 mainstream clinical ICB
signatures (Ayers 18-gene GEP, CD8 Exhaustion, TLS/B-cell, and Mariathasan Pan-F-TBRS CAF).

Uses strictly verified real raw-UMI single-cell profiles already archived in the project:
  - CRC (11) & NSCLC (5): archive/original_layout/phase3/score_bridge/lineage_profiles.npz
  - Pretreatment Melanoma (22): data/tumor_attribution/melanoma_BT_lineage_pseudobulk.tsv.gz
  - Pretreatment Urothelial/Bladder (8): data/tumor_attribution/GSM*_Patient*Tumor_matrix.mtx.gz
    using the identical marker_attribution.py depth-2 gates (excluding post-treatment 7B).
"""
from pathlib import Path
from math import comb
import gzip
import os
import re
import numpy as np
import pandas as pd
from scipy.io import mmread
from scipy.stats import spearmanr

ROOT = Path(os.environ.get("NEUTIFN_ROOT", Path(__file__).resolve().parents[2]))
DATA = Path(os.environ.get("NEUTIFN_DATA", ROOT / "data"))
OUT = DATA / "clinical_pancohort_benchmark"
OUT.mkdir(parents=True, exist_ok=True)
D_ATTR = DATA / "tumor_attribution"

LINEAGES = ["Neutrophil", "myeloid", "epithelial", "T_NK", "B", "stroma", "other"]

# Exact depth-2 marker gates copied verbatim from source code/tumor_attribution/marker_attribution.py
BLADDER_MARKERS = {
    "Neutrophil": "FCGR3B CSF3R CEACAM8 CXCR2".split(),
    "Epithelial": "EPCAM KRT8 KRT18 KRT19".split(),
    "Myeloid": "LST1 CTSS TYROBP FCER1G".split(),
    "T/NK": "CD3D CD3E NKG7 KLRD1".split(),
    "B/plasma": "CD79A CD79B MS4A1 MZB1".split(),
    "Endothelial": "PECAM1 VWF CLDN5 EMCN".split(),
    "Stromal": "COL1A1 COL1A2 DCN LUM".split(),
}

# 4 canonical clinical ICB immune signatures (exact published gene lists + HGNC aliases where relevant)
NEW_ICB_SIGS = {
    "Ayers 18-gene GEP": (
        "T_NK", "Clinical ICB",
        ["TIGIT", "CD27", "CD8A", "PDCD1LG2", "LAG3", "CD274", "CXCR6", "CMKLR1",
         "NKG7", "CCL5", "PSMB10", "IDO1", "CXCL9", "HLA-DQA1", "CD276", "STAT1",
         "HLA-DRB1", "HLA-E"],
        "Ayers et al., J. Clin. Invest. 127, 2930-2940 (2017); original clinical assay uses housekeeping-normalized weighted linear combination; scored here as equal-weight member gene set",
    ),
    "CD8 exhaustion": (
        "T_NK", "Clinical ICB",
        ["PDCD1", "LAG3", "TIGIT", "HAVCR2", "CTLA4", "TOX", "ENTPD1", "CXCL13", "LAYN", "EOMES"],
        "Curated 10-gene canonical CD8 T-cell exhaustion marker panel (this study, combining core inhibitory receptors and exhaustion transcription/effector markers)",
    ),
    "TLS / B-cell": (
        "B", "Clinical ICB",
        ["CD79A", "CD79B", "MS4A1", "CD19", "BANK1", "BLK", "FCRL2", "TNFRSF17", "MZB1"],
        "Curated 9-gene canonical tertiary lymphoid structure / B- and plasma-cell marker panel (this study); 4 genes (CD79A, CD79B, MS4A1, MZB1) overlap the independent bladder/melanoma B/plasma gate and are checked in a 5-gene non-overlapping sensitivity analysis",
    ),
    "Pan-F-TBRS (CAF)": (
        "stroma", "Clinical ICB",
        ["ACTA2", "ACTG2", "ADAM12", "ADAM19", "CNN1", "COL4A1", "CTGF", "CCN2",
         "CTPS1", "FAM101B", "RFLNB", "FSTL3", "HSPB1", "IGFBP3", "PXDC1", "SEMA7A",
         "SH3PXD2A", "TAGLN", "TGFBI", "TNS1", "TPM1"],
        "Mariathasan et al., Nature 554, 544-548 (2018) 19-gene pan-fibroblast TGF-beta response signature (including HGNC aliases CCN2=CTGF and RFLNB=FAM101B)",
    ),
}

TLS_NONGATE_5 = ["CD19", "BANK1", "BLK", "FCRL2", "TNFRSF17"]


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


def load_28_signatures():
    frozen = OUT / "source_fidelity_28sigs_membership.tsv"
    wb_path = ROOT / "manuscript/Supplementary Data 1.xlsx"
    provenance = {}
    if wb_path.exists():
        m1 = pd.read_excel(wb_path, sheet_name="Marker membership")
        m2 = pd.read_excel(wb_path, sheet_name="ICI membership")
    elif frozen.exists():
        fm = pd.read_table(frozen)
        sigs = {s: g["gene"].tolist() for s, g in fm.groupby("signature", sort=False)}
        parent_map = {s: (g["named_parent"].iloc[0], g["sig_class"].iloc[0]) for s, g in fm.groupby("signature", sort=False)}
        provenance = {s: g["provenance"].iloc[0] for s, g in fm.groupby("signature", sort=False)}
        return sigs, parent_map, provenance
    else:
        raise FileNotFoundError(f"Neither {wb_path} nor {frozen} found")

    parent_map = {
        "NeutIFN-15": ("Neutrophil", "Pathway-state (IFN)"),
        "Neutrophil abundance": ("Neutrophil", "Lineage-identity"),
        "ISG.RS": ("epithelial", "Pathway-state (IFN)"),
        "IFN-gamma-6": ("myeloid", "Pathway-state (IFN)"),
        "IMmotion150 Teff": ("T_NK", "Lineage-identity"),
        "IMmotion150 Angio": ("stroma", "Lineage-identity"),
        "IMmotion150 Myeloid": ("myeloid", "Pathway-state (Inflamm.)"),
    }
    default_prov = {
        "NeutIFN-15": "Benguigui et al., Cancer Cell 42, 253-265.e12 (2024)",
        "Neutrophil abundance": "Becht et al., Genome Biol. 17, 218 (2016)",
        "ISG.RS": "Benci et al., Cell 178, 933-948.e14 (2019)",
        "IFN-gamma-6": "Ayers et al., J. Clin. Invest. 127, 2930-2940 (2017)",
        "IMmotion150 Teff": "McDermott et al., Nat. Med. 24, 749-757 (2018)",
        "IMmotion150 Angio": "McDermott et al., Nat. Med. 24, 749-757 (2018)",
        "IMmotion150 Myeloid": "McDermott et al., Nat. Med. 24, 749-757 (2018)",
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
        provenance[sig] = default_prov.get(sig, "Luca et al., Cell 184, 5482-5496.e28 (2021) EcoTyper carcinoma cell states")
    for sig, g in m2.groupby("signature", sort=False):
        sigs[sig] = g["gene"].tolist()
        provenance[sig] = default_prov.get(sig, "Published immunotherapy signature")

    for sig, (par, scls, glist, prov) in NEW_ICB_SIGS.items():
        sigs[sig] = glist
        parent_map[sig] = (par, scls)
        provenance[sig] = prov

    assert len(sigs) == 28, f"Expected 28 signatures, got {len(sigs)}"
    return sigs, parent_map, provenance


def load_crc_nsclc():
    npz_candidates = [
        DATA / "clinical_and_mechanism_audit/replay_inputs/lineage_profiles.npz",
        ROOT / "archive/original_layout/phase3/score_bridge/lineage_profiles.npz",
    ]
    npz_path = next((p for p in npz_candidates if p.exists()), None)
    assert npz_path is not None, f"Missing lineage_profiles.npz in {npz_candidates}"
    npz = np.load(npz_path)
    gene_index = pd.Index(npz["genes"].astype(str))
    keys = pd.DataFrame(npz["keys"], columns=["cohort", "patient", "tissue", "lineage"])
    counts_all = npz["counts"]
    samples = {}
    for (co, pat, tis), grp in keys[keys.tissue.isin(["blood", "tumor"])].groupby(["cohort", "patient", "tissue"]):
        mat = pd.DataFrame(counts_all[grp.index], index=grp.lineage).reindex(LINEAGES, fill_value=0).to_numpy(dtype=float)
        samples[(co, pat, tis)] = (gene_index, mat, mat.sum(axis=1))
    return samples


def load_melanoma_bt():
    pb = pd.read_table(D_ATTR / "melanoma_BT_lineage_pseudobulk.tsv.gz", index_col=0)
    gene_index = pd.Index(pb.index.astype(str))
    lin_map = {
        "Neutrophil": "Neutrophil",
        "Myeloid": "myeloid",
        "Malignant": "epithelial",  # malignant tumor-cell slot
        "T/NK": "T_NK",
        "B/plasma": "B",
        "Stromal": "stroma",
        "Endothelial": "stroma",
        "Conflicting": "other",
        "Unassigned": "other",
    }
    pats = sorted(set(c.split("__")[0] for c in pb.columns))
    samples = {}
    for pat in pats:
        mat = np.zeros((len(LINEAGES), len(gene_index)), dtype=float)
        for col in pb.columns:
            p0, l0 = col.split("__", 1)
            if p0 == pat:
                mat[LINEAGES.index(lin_map[l0])] += pb[col].to_numpy(dtype=float)
        samples[("Melanoma", str(pat), "tumor")] = (gene_index, mat, mat.sum(axis=1))
    return samples


def load_bladder_pre():
    lin_map = {
        "Neutrophil": "Neutrophil",
        "Myeloid": "myeloid",
        "Epithelial": "epithelial",
        "T/NK": "T_NK",
        "B/plasma": "B",
        "Stromal": "stroma",
        "Endothelial": "stroma",
        "Conflicting": "other",
        "Unassigned": "other",
    }
    samples = {}
    marker_genes = sum(BLADDER_MARKERS.values(), [])
    for mat_path in sorted(D_ATTR.glob("GSM*_Patient*Tumor_matrix.mtx.gz")):
        idx = mat_path.name.split("_")[1].replace("Tumor", "")
        if idx == "Patient7B":  # post-treatment excluded identically to paper
            continue
        ap = str(mat_path).replace("matrix.mtx.gz", "")
        gs = pd.read_csv(ap + "genes.tsv.gz", sep="\t", header=None)
        with gzip.open(mat_path, "rb") as fh:
            counts = mmread(fh).tocsr()
        if gs.shape[1] > 2:
            good = gs.iloc[:, 2].eq("Gene Expression").to_numpy()
            counts = counts[good]
            gs = gs[good]
        genes = gs.iloc[:, 1].astype(str).to_numpy()
        # Sum duplicate gene symbols if any (first check unique for markers)
        row_idx = pd.Index(genes)
        m_pos = [np.flatnonzero(row_idx == g)[0] for g in marker_genes]
        m_sub = counts[m_pos].tocsr()
        marker_counts = []
        offset = 0
        for _, glist in BLADDER_MARKERS.items():
            k = len(glist)
            marker_counts.append(np.asarray((m_sub[offset:offset + k] > 0).sum(axis=0)).ravel())
            offset += k
        mc = np.column_stack(marker_counts)
        gates = mc >= 2
        gates[gates[:, 0], 2] = False  # Neutrophil supersedes pan-Myeloid
        n_hit = gates.sum(axis=1)
        labels = np.where(n_hit == 1, np.array(list(BLADDER_MARKERS))[gates.argmax(axis=1)],
                          np.where(n_hit == 0, "Unassigned", "Conflicting"))

        # Deduplicate gene rows if duplicated symbols exist
        uniq_genes, inv = np.unique(genes, return_inverse=True)
        mat = np.zeros((len(LINEAGES), len(uniq_genes)), dtype=float)
        for raw_cls in np.unique(labels):
            cell_mask = labels == raw_cls
            if not cell_mask.any():
                continue
            vec = np.asarray(counts[:, cell_mask].sum(axis=1)).ravel()
            # Aggregate into unique genes
            agg = np.bincount(inv, weights=vec, minlength=len(uniq_genes))
            mat[LINEAGES.index(lin_map[raw_cls])] += agg
        pat = re.sub("[AB]$", "", idx)
        samples[("Bladder", pat, "tumor")] = (pd.Index(uniq_genes), mat, mat.sum(axis=1))
    assert len(samples) == 8, f"Expected 8 bladder patients, got {len(samples)}"
    return samples


def main():
    sigs, parent_map, provenance = load_28_signatures()
    all_samples = {}
    all_samples.update(load_crc_nsclc())
    all_samples.update(load_melanoma_bt())
    all_samples.update(load_bladder_pre())

    # Export frozen 28-signature membership + provenance table
    mem_rows = []
    for sig, genes in sigs.items():
        par, scls = parent_map[sig]
        for g in genes:
            mem_rows.append(dict(
                signature=sig, sig_class=scls, named_parent=par, gene=g,
                scoring_rule="Equal-weight within-specimen midrank percentile (positive direction)",
                provenance=provenance[sig],
            ))
    pd.DataFrame(mem_rows).to_csv(OUT / "source_fidelity_28sigs_membership.tsv", sep="\t", index=False)

    print(f"Loaded {len(all_samples)} sample-tissue matrices across CRC, NSCLC, Melanoma (22 BT), Bladder (8 pre).")

    rows, phase_rows = [], []
    for sig, genes in sigs.items():
        named_parent, sig_class = parent_map[sig]
        p_idx = LINEAGES.index(named_parent)

        for (co, pat, tis), (gene_index, mat, tot_umi) in all_samples.items():
            # Deduplicate alias matches cleanly (e.g. CTGF/CCN2)
            ix = np.unique(gene_index.get_indexer(genes))
            ix = ix[ix >= 0]
            if len(ix) == 0:
                continue
            mol = mat[:, ix].sum(axis=1)
            tot_mol = mol.sum()
            tot_rna = tot_umi.sum()
            if tot_mol <= 0 or tot_rna <= 0:
                continue
            sh = shapley_shares(mat, ix)
            winner_idx = int(np.argmax(sh))

            for l_i, lin in enumerate(LINEAGES):
                f_c = tot_umi[l_i] / tot_rna
                m_c = mol[l_i] / tot_mol
                if tot_umi[l_i] > 0 and (tot_mol - mol[l_i]) > 0 and (tot_rna - tot_umi[l_i]) > 0:
                    d_c = mol[l_i] / tot_umi[l_i]
                    d_other = (tot_mol - mol[l_i]) / (tot_rna - tot_umi[l_i])
                    r_c = d_c / d_other
                else:
                    r_c = np.nan
                rows.append(dict(
                    signature=sig, sig_class=sig_class, named_parent=named_parent,
                    cohort=co, patient=pat, tissue=tis, lineage=lin,
                    n_genes_avail=len(ix), rna_fraction=f_c,
                    mol_share=m_c, score_share=sh[l_i], rel_density=r_c,
                    is_leader=(l_i == winner_idx), is_named_parent=(l_i == p_idx),
                ))

            f_p = tot_umi[p_idx] / tot_rna
            m_p = mol[p_idx] / tot_mol
            s_p = sh[p_idx]
            d_p = mol[p_idx] / tot_umi[p_idx] if tot_umi[p_idx] > 0 else np.nan
            d_rest = (tot_mol - mol[p_idx]) / (tot_rna - tot_umi[p_idx]) if (tot_rna - tot_umi[p_idx]) > 0 else np.nan
            r_p = d_p / d_rest if (d_rest and d_rest > 0 and np.isfinite(d_p)) else np.nan
            req_r_50 = (1.0 - f_p) / f_p if f_p > 0 else np.nan
            phase_rows.append(dict(
                signature=sig, sig_class=sig_class, named_parent=named_parent,
                cohort=co, patient=pat, tissue=tis, n_genes_avail=len(ix),
                parent_rna_fraction=f_p, parent_rel_density=r_p,
                required_density_for_50pct=req_r_50,
                fidelity_ratio=r_p / req_r_50 if (req_r_50 and req_r_50 > 0 and np.isfinite(r_p)) else np.nan,
                parent_mol_share=m_p, parent_score_share=s_p,
                parent_leads=(winner_idx == p_idx),
                leading_lineage=LINEAGES[winner_idx],
            ))

    df_all = pd.DataFrame(rows)
    df_phase = pd.DataFrame(phase_rows)

    sum_28 = df_all.groupby(["signature", "sig_class", "named_parent", "cohort", "tissue", "lineage"], sort=False).agg(
        patients=("patient", "size"),
        leads=("is_leader", "sum"),
        median_score_share=("score_share", "median"),
        median_mol_share=("mol_share", "median"),
        median_rna_fraction=("rna_fraction", "median"),
        median_rel_density=("rel_density", "median"),
    ).reset_index()

    phase_sum = df_phase.groupby(["signature", "sig_class", "named_parent", "cohort", "tissue"], sort=False).agg(
        patients=("patient", "size"),
        n_pos_parent=("parent_rna_fraction", lambda s: int((s > 0).sum())),
        n_mol_gt_50=("parent_mol_share", lambda s: int((s >= 0.5).sum())),
        n_score_gt_50=("parent_score_share", lambda s: int((s >= 0.5).sum())),
        parent_leads=("parent_leads", "sum"),
        median_rna_frac=("parent_rna_fraction", "median"),
        median_rel_density=("parent_rel_density", "median"),
        median_req_density_50=("required_density_for_50pct", "median"),
        median_mol_share=("parent_mol_share", "median"),
        median_score_share=("parent_score_share", "median"),
    ).reset_index()

    sum_28.to_csv(OUT / "source_fidelity_4cancers_28sigs_summary.tsv", sep="\t", index=False)
    phase_sum.to_csv(OUT / "source_fidelity_4cancers_28sigs_phase.tsv", sep="\t", index=False)
    df_phase.to_csv(OUT / "source_fidelity_4cancers_28sigs_patients.tsv", sep="\t", index=False)

    # Patient-level Eq. (2) vs Shapley concordance summary across 27 named-parent signatures (excluding IFN-gamma-6)
    tpat = df_phase[(df_phase.tissue == "tumor") & (df_phase.signature != "IFN-gamma-6")].copy()
    valid = tpat[np.isfinite(tpat.parent_rel_density) & (tpat.parent_rna_fraction > 0)].copy()
    rho_mol_sh = float(spearmanr(valid.parent_mol_share, valid.parent_score_share).statistic)
    above = valid[valid.parent_mol_share >= 0.5]
    below = valid[valid.parent_mol_share < 0.5]
    print(f"\n=== PATIENT-LEVEL EQ.(2) vs SHAPLEY CONCORDANCE (27 named-parent sigs, n={len(valid)} defined tumor-sig pairs) ===")
    print(f"  Spearman rho(mol_share, shapley_share) = {rho_mol_sh:.4f}")
    print(f"  Above 50% mol boundary (n={len(above)}): parent leads Shapley in {int(above.parent_leads.sum())}/{len(above)} ({100*above.parent_leads.mean():.2f}%)")
    print(f"  Below 50% mol boundary (n={len(below)}): parent leads Shapley in {int(below.parent_leads.sum())}/{len(below)} ({100*below.parent_leads.mean():.2f}%)")

    # Non-overlapping 5-gene TLS/B-cell sensitivity check (excluding the 4 B/plasma gate genes CD79A, CD79B, MS4A1, MZB1)
    tls_sens_rows = []
    b_idx = LINEAGES.index("B")
    for (co, pat, tis), (gene_index, mat, tot_umi) in all_samples.items():
        if tis != "tumor":
            continue
        for label, glist in [("TLS_full_9", sigs["TLS / B-cell"]), ("TLS_nongate_5", TLS_NONGATE_5)]:
            ix = np.unique(gene_index.get_indexer(glist))
            ix = ix[ix >= 0]
            mol = mat[:, ix].sum(axis=1)
            tot_mol = mol.sum()
            tot_rna = tot_umi.sum()
            if tot_mol <= 0 or tot_rna <= 0:
                continue
            sh = shapley_shares(mat, ix)
            winner_idx = int(np.argmax(sh))
            f_p = tot_umi[b_idx] / tot_rna
            m_p = mol[b_idx] / tot_mol
            s_p = sh[b_idx]
            d_p = mol[b_idx] / tot_umi[b_idx] if tot_umi[b_idx] > 0 else np.nan
            d_rest = (tot_mol - mol[b_idx]) / (tot_rna - tot_umi[b_idx]) if (tot_rna - tot_umi[b_idx]) > 0 else np.nan
            r_p = d_p / d_rest if (d_rest and d_rest > 0 and np.isfinite(d_p)) else np.nan
            tls_sens_rows.append(dict(
                cohort=co, patient=pat, panel=label, n_genes_avail=len(ix),
                b_rna_frac=f_p, b_rel_density=r_p, b_mol_share=m_p, b_score_share=s_p,
                b_leads=(winner_idx == b_idx),
            ))
    tls_df = pd.DataFrame(tls_sens_rows)
    tls_sum = tls_df.groupby(["cohort", "panel"], sort=False).agg(
        patients=("patient", "size"),
        n_mol_gt_50=("b_mol_share", lambda s: int((s >= 0.5).sum())),
        b_leads=("b_leads", "sum"),
        median_rna_frac=("b_rna_frac", "median"),
        median_rel_density=("b_rel_density", "median"),
        median_mol_share=("b_mol_share", "median"),
        median_score_share=("b_score_share", "median"),
    ).reset_index()
    tls_sum.to_csv(OUT / "source_fidelity_tls_nongate_sensitivity.tsv", sep="\t", index=False)
    print("\n=== TLS/B-CELL FULL 9-GENE vs NON-GATE 5-GENE SENSITIVITY ===")
    print(tls_sum.round(4).to_string(index=False))

    print("\n=== KEY CLINICAL ICB & BENCHMARK SIGNATURES ACROSS 4 CANCERS (TUMOR) ===")
    key_sigs = ["NeutIFN-15", "ISG.RS", "IFN-gamma-6", "Ayers 18-gene GEP",
                "IMmotion150 Teff", "CD8 exhaustion", "TLS / B-cell", "Pan-F-TBRS (CAF)",
                "Neutrophil abundance", "IMmotion150 Angio", "IMmotion150 Myeloid",
                "Fibroblast S03", "Fibroblast S05", "Monocyte/macrophage S03", "Monocyte/macrophage S08"]
    sub = phase_sum[(phase_sum.tissue == "tumor") & (phase_sum.signature.isin(key_sigs))]
    print(sub[["signature", "cohort", "patients", "named_parent", "median_rna_frac", "median_rel_density",
               "median_mol_share", "median_score_share", "parent_leads"]].round(3).to_string(index=False))

    print("\n=== AYERS 18-GENE GEP & CD8 EXHAUSTION & TLS & PAN-F-TBRS 7-LINEAGE SCORE SHARES (%) ===")
    for s in ["Ayers 18-gene GEP", "CD8 exhaustion", "TLS / B-cell", "Pan-F-TBRS (CAF)", "NeutIFN-15", "Fibroblast S05"]:
        p = sum_28[(sum_28.tissue == "tumor") & (sum_28.signature == s)].pivot(
            index="cohort", columns="lineage", values="median_score_share"
        ).reindex(index=["CRC", "NSCLC", "Melanoma", "Bladder"], columns=LINEAGES).mul(100).round(1)
        print(f"\n[{s}]")
        print(p.to_string())


if __name__ == "__main__":
    main()
