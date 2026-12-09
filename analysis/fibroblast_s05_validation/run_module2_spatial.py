import os
"""Module 2: In-situ dissociation-free spatial validation of Fibroblast S05 vs
Fibroblast S03 & Pan-F-TBRS (CAF) (plus NeutIFN-15 sanity check) across:
  (A) GeoMx WTA (10 CRC patients, CORE+INV segments, PanCK+ epithelium vs PanCK- stroma)
  (B) Visium HD 8 um (3 independent CRC sections: P1CRC, P2CRC, P5CRC; all in-tissue bins in denominator)

Strictly read-only access to data/spatial_validation/raw/.
All outputs written exclusively to data/fibroblast_s05_validation/.
"""
from pathlib import Path
import gzip
import h5py
import numpy as np
import pandas as pd
from scipy.sparse import csc_matrix
from scipy.stats import wilcoxon, spearmanr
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
RAW_SPATIAL = DATA / "spatial_validation" / "raw"
MEM_PATH = (
    DATA / "clinical_pancohort_benchmark" / "source_fidelity_28sigs_membership.tsv"
    if (DATA / "clinical_pancohort_benchmark" / "source_fidelity_28sigs_membership.tsv").exists()
    else CODE / "clinical_pancohort_benchmark" / "source_fidelity_28sigs_membership.tsv"
)
OUT = DATA / "fibroblast_s05_validation"

SAMPLES = {"P1CRC": "GSM8594567", "P2CRC": "GSM8594568", "P5CRC": "GSM8594569"}

# Exact epithelial set from source code/spatial_validation/analyze.py
EPITHELIAL = {
    "Tumor I", "Tumor II", "Tumor III", "Tumor IV", "Tumor V",
    "Epithelial", "Enterocyte", "Goblet", "Neuroendocrine", "Tuft",
}
TUMOR_ONLY = {"Tumor I", "Tumor II", "Tumor III", "Tumor IV", "Tumor V"}
# Explicit fibroblast labels present in the authors' Visium HD metadata
FIBROBLAST = {
    "CAF", "Fibroblast", "Myofibroblast", "Proliferating Fibroblast", "Vascular Fibroblast",
}
# Broader stromal compartment (matching scRNA-seq stroma = fibroblast + vascular/smooth muscle/pericyte/endothelial)
STROMA_BROAD = FIBROBLAST | {
    "Pericytes", "Smooth Muscle", "vSM", "SM Stress Response", "Unknown III (SM)",
    "Endothelial", "Lymphatic Endothelial", "Adipocyte",
}
MYELOID = {"Macrophage", "Proliferating Macrophages", "cDC I", "mRegDC", "pDC", "Mast"}


def analyze_geomx():
    seg = pd.read_table(OUT / "module2_geomx_segments_raw.tsv")
    cov = pd.read_table(OUT / "module2_geomx_coverage.tsv")

    summary_rows = []
    patient_tables = []

    for (sig, mode), grp in seg.groupby(["signature", "mapping_mode"], sort=False):
        # Verify segment counts and matched ROI pairs (94 pairs expected)
        n_pos_seg = int((grp["mask"] == "PanCK+").sum())
        n_neg_seg = int((grp["mask"] == "PanCK-").sum())

        # Patient-level paired medians (exact same convention as analysis_3_source_fidelity_and_geomx.py)
        pat_mask = grp.groupby(["patient", "mask"], as_index=False).agg(
            n_segments=("dcc", "size"),
            median_mean_log2_q3=("mean_log2_q3", "median"),
            median_median_log2_q3=("median_log2_q3", "median"),
            median_frac_loq=("frac_above_LOQ", "median"),
            median_n_loq=("n_above_LOQ", "median"),
            median_midrank_pct=("midrank_pct", "median"),
            median_sum_q3=("sum_q3", "median"),
        )
        pat_mask["signature"] = sig
        pat_mask["mapping_mode"] = mode
        patient_tables.append(pat_mask)

        # Matched ROI pairs (patient + roi + region)
        pos_df = grp[grp["mask"] == "PanCK+"].set_index(["patient", "roi", "region"])
        neg_df = grp[grp["mask"] == "PanCK-"].set_index(["patient", "roi", "region"])
        shared_roi = pos_df.index.intersection(neg_df.index)
        n_pairs = len(shared_roi)

        for metric_pat, metric_seg in [
            ("median_mean_log2_q3", "mean_log2_q3"),
            ("median_median_log2_q3", "median_log2_q3"),
            ("median_frac_loq", "frac_above_LOQ"),
            ("median_midrank_pct", "midrank_pct"),
        ]:
            piv = pat_mask.pivot(index="patient", columns="mask", values=metric_pat)
            diff_pat = piv["PanCK+"] - piv["PanCK-"]
            w_pat_stat, w_pat_p = wilcoxon(piv["PanCK+"], piv["PanCK-"])
            rho_pat, rho_p = spearmanr(piv["PanCK+"], piv["PanCK-"])

            # ROI-pair level
            p_roi = pos_df.loc[shared_roi, metric_seg].to_numpy(float)
            n_roi = neg_df.loc[shared_roi, metric_seg].to_numpy(float)
            diff_roi = p_roi - n_roi
            w_roi_stat, w_roi_p = wilcoxon(p_roi, n_roi)

            summary_rows.append(dict(
                platform="GeoMx_WTA",
                signature=sig,
                mapping_mode=mode,
                genes_covered=int(grp["genes_covered"].iloc[0]),
                metric=metric_seg,
                n_patients=len(piv),
                n_panck_pos_seg=n_pos_seg,
                n_panck_neg_seg=n_neg_seg,
                n_matched_roi_pairs=n_pairs,
                panck_pos_pat_median=float(piv["PanCK+"].median()),
                panck_pos_pat_q25=float(piv["PanCK+"].quantile(0.25)),
                panck_pos_pat_q75=float(piv["PanCK+"].quantile(0.75)),
                panck_neg_pat_median=float(piv["PanCK-"].median()),
                panck_neg_pat_q25=float(piv["PanCK-"].quantile(0.25)),
                panck_neg_pat_q75=float(piv["PanCK-"].quantile(0.75)),
                pat_diff_pos_minus_neg_median=float(diff_pat.median()),
                pat_n_pos_gt_neg=int((diff_pat > 0).sum()),
                pat_wilcoxon_p=float(w_pat_p),
                pat_spearman_rho=float(rho_pat),
                pat_spearman_p=float(rho_p),
                roi_diff_pos_minus_neg_median=float(np.median(diff_roi)),
                roi_n_pos_gt_neg=int((diff_roi > 0).sum()),
                roi_wilcoxon_p=float(w_roi_p),
            ))

    pat_all = pd.concat(patient_tables, ignore_index=True)
    sum_df = pd.DataFrame(summary_rows)
    pat_all.to_csv(OUT / "module2_geomx_patient_summary.tsv", sep="\t", index=False)
    sum_df.to_csv(OUT / "module2_geomx_stats.tsv", sep="\t", index=False)
    return sum_df, pat_all, seg


def analyze_visium_hd():
    mem = pd.read_table(MEM_PATH)
    target_sigs = ["Fibroblast S05", "Fibroblast S03", "Pan-F-TBRS (CAF)", "NeutIFN-15"]
    sig_genes_raw = {s: list(dict.fromkeys(mem.loc[mem.signature == s, "gene"].tolist())) for s in target_sigs}

    alias_map = {
        "KRTAP5.7": "KRTAP5-7",
        "BORCS8.MEF2B": "BORCS8-MEF2B",
        "C6orf203": "MTRES1",
        "CASC1": "DNAAF10",
        "NKX3.2": "NKX3-2",
        "FAM26E": "CALHM5",
        "GPR1": "CMKLR2",
        "CTGF": "CCN2",
        "FAM101B": "RFLNB",
    }

    vis_rows = []
    vis_detail_rows = []

    for patient, gsm in SAMPLES.items():
        h5_path = RAW_SPATIAL / f"{gsm}_{patient}_filtered_feature_bc_matrix.h5"
        meta_path = RAW_SPATIAL / f"{gsm}_{patient}_Metadata.parquet.gz"
        print(f"Processing Visium HD {patient} ({gsm})...", flush=True)

        with h5py.File(h5_path, "r") as f:
            m = f["matrix"]
            features = m["features/name"].asstr()[:]
            feat_to_idx = {}
            for idx_f, fname in enumerate(features):
                feat_to_idx.setdefault(fname, []).append(idx_f)

            # Build union of all target gene indices (strict frozen)
            sig_idx_map = {}
            sig_cov_map = {}
            all_gi = []
            for sig, glist in sig_genes_raw.items():
                hits = [g for g in glist if g in feat_to_idx]
                idxs = []
                for g in hits:
                    idxs.extend(feat_to_idx[g])
                idxs = sorted(set(idxs))
                sig_idx_map[sig] = idxs
                sig_cov_map[sig] = (len(hits), len(glist))
                all_gi.extend(idxs)

                # Also check alias count for logging
                exp_hits = list(hits)
                for g in glist:
                    if g not in feat_to_idx and g in alias_map and alias_map[g] in feat_to_idx:
                        if alias_map[g] not in exp_hits:
                            exp_hits.append(alias_map[g])
                if patient == "P1CRC":
                    print(f"  Visium HD feature coverage {sig:18s}: strict={len(hits)}/{len(glist)}, expanded={len(exp_hits)}/{len(glist)}")

            all_gi = np.array(sorted(set(all_gi)), dtype=np.int64)
            gi_pos = {gidx: k for k, gidx in enumerate(all_gi)}

            barcodes = m["barcodes"].asstr()[:]
            indptr = m["indptr"][:].astype("int64")
            n_bins = len(barcodes)
            sub_counts = np.zeros((n_bins, len(all_gi)), dtype=np.int32)
            library = np.zeros(n_bins, dtype=np.int64)

            for start in range(0, n_bins, 8192):
                stop = min(start + 8192, n_bins)
                sl = slice(indptr[start], indptr[stop])
                sp = csc_matrix(
                    (m["data"][sl], m["indices"][sl], indptr[start:stop + 1] - indptr[start]),
                    shape=(len(features), stop - start),
                )
                sub_counts[start:stop] = sp[all_gi, :].T.toarray()
                library[start:stop] = np.asarray(sp.sum(axis=0)).ravel()

        # Align with metadata identically to source code/spatial_validation/analyze.py
        with gzip.open(meta_path, "rb") as fh:
            meta = pd.read_parquet(fh)
        tissue = meta.loc[meta.tissue.astype(int).eq(1)].set_index("barcode")
        assert len(tissue.index.difference(barcodes)) == 0 and len(pd.Index(barcodes).difference(tissue.index)) == 0
        meta = tissue.loc[barcodes]

        classes = meta.DeconvolutionClass.fillna("unclassified").astype(str)
        singlet = classes.eq("singlet")
        label = meta.DeconvolutionLabel1.fillna("unclassified").astype(str)
        unsupervised_ep = meta.UnsupervisedL1.isin(["Tumor", "Intestinal Epithelial"])

        masks = {
            "all_in_tissue": np.ones(len(meta), dtype=bool),
            "epithelial_singlet": (singlet & label.isin(EPITHELIAL)).to_numpy(),
            "tumor_singlet": (singlet & label.isin(TUMOR_ONLY)).to_numpy(),
            "fibroblast_singlet": (singlet & label.isin(FIBROBLAST)).to_numpy(),
            "all_stroma_singlet": (singlet & label.isin(STROMA_BROAD)).to_numpy(),
            "myeloid_singlet": (singlet & label.isin(MYELOID)).to_numpy(),
            "neutrophil_singlet": (singlet & label.eq("Neutrophil")).to_numpy(),
            "all_singlets": singlet.to_numpy(),
            "non_singlet_or_unclassified": (~singlet).to_numpy(),
            "epithelial_unsupervised_cluster": unsupervised_ep.to_numpy(),
        }

        tot_lib = float(library.sum())

        for sig in target_sigs:
            cols = [gi_pos[gidx] for gidx in sig_idx_map[sig]]
            sig_bin_umi = sub_counts[:, cols].sum(axis=1).astype(np.int64)
            tot_sig_umi = float(sig_bin_umi.sum())
            n_cov, n_tot = sig_cov_map[sig]

            # Per-category breakdown
            for cat, m_arr in masks.items():
                c_umi = float(sig_bin_umi[m_arr].sum())
                c_lib = float(library[m_arr].sum())
                c_bins = int(m_arr.sum())
                mol_share = c_umi / tot_sig_umi if tot_sig_umi > 0 else np.nan
                lib_share = c_lib / tot_lib if tot_lib > 0 else np.nan
                # Relative molecular density in this bin category vs all other bins
                rest_umi = tot_sig_umi - c_umi
                rest_lib = tot_lib - c_lib
                if c_lib > 0 and rest_lib > 0 and rest_umi > 0:
                    rel_dens = (c_umi / c_lib) / (rest_umi / rest_lib)
                else:
                    rel_dens = np.nan
                vis_rows.append(dict(
                    platform="Visium_HD_8um",
                    patient=patient,
                    signature=sig,
                    genes_covered=n_cov,
                    genes_in_list=n_tot,
                    category=cat,
                    all_bins=len(meta),
                    category_bins=c_bins,
                    total_sig_umi=int(tot_sig_umi),
                    category_sig_umi=int(c_umi),
                    mol_share=mol_share,
                    library_share=lib_share,
                    rel_density=rel_dens,
                ))

            # Also record detailed singlet-label breakdown for Fibroblast S05 and S03
            if sig in ("Fibroblast S05", "Fibroblast S03", "Pan-F-TBRS (CAF)"):
                grp_key = np.where(singlet, "singlet / " + label, classes + " / unsplit")
                df_tmp = pd.DataFrame({"group": grp_key, "sig_umi": sig_bin_umi, "library": library, "bins": 1})
                agg = df_tmp.groupby("group", as_index=False).sum()
                agg["patient"] = patient
                agg["signature"] = sig
                agg["mol_share"] = agg["sig_umi"] / tot_sig_umi
                agg["lib_share"] = agg["library"] / tot_lib
                vis_detail_rows.append(agg)

    vis_df = pd.DataFrame(vis_rows)
    vis_detail_df = pd.concat(vis_detail_rows, ignore_index=True)
    vis_df.to_csv(OUT / "module2_visium_hd_summary.tsv", sep="\t", index=False)
    vis_detail_df.to_csv(OUT / "module2_visium_hd_by_label.tsv", sep="\t", index=False)
    return vis_df


def main():
    geomx_stats, geomx_pat, geomx_seg = analyze_geomx()
    vis_df = analyze_visium_hd()

    # Build unified Module 2 deliverable table: module2_spatial_fibro.tsv
    # Compact side-by-side summary of GeoMx + Visium HD key metrics
    unified_rows = []
    for _, r in geomx_stats[geomx_stats["mapping_mode"] == "strict_frozen"].iterrows():
        unified_rows.append(dict(
            platform="GeoMx_WTA_10CRC",
            sample_or_scope="10_patients_94_ROI_pairs",
            signature=r["signature"],
            genes_covered=r["genes_covered"],
            metric=r["metric"],
            epithelial_value=r["panck_pos_pat_median"],
            stromal_value=r["panck_neg_pat_median"],
            epi_minus_stroma_or_ratio=r["pat_diff_pos_minus_neg_median"],
            epi_gt_stroma_count=f"{int(r['pat_n_pos_gt_neg'])}/10 pat ({int(r['roi_n_pos_gt_neg'])}/{int(r['n_matched_roi_pairs'])} ROIs)",
            p_value=r["pat_wilcoxon_p"],
            extra_stat=f"ROI_p={r['roi_wilcoxon_p']:.3e}; pat_rho={r['pat_spearman_rho']:.3f}",
        ))

    for (pat, sig), g in vis_df.groupby(["patient", "signature"], sort=False):
        g = g.set_index("category")
        epi_sh = float(g.loc["epithelial_singlet", "mol_share"])
        fib_sh = float(g.loc["fibroblast_singlet", "mol_share"])
        str_sh = float(g.loc["all_stroma_singlet", "mol_share"])
        epi_d = float(g.loc["epithelial_singlet", "rel_density"])
        fib_d = float(g.loc["fibroblast_singlet", "rel_density"])
        str_d = float(g.loc["all_stroma_singlet", "rel_density"])
        unified_rows.append(dict(
            platform="Visium_HD_8um",
            sample_or_scope=pat,
            signature=sig,
            genes_covered=int(g.loc["all_in_tissue", "genes_covered"]),
            metric="raw_UMI_share_epi_vs_fibroblast_singlet",
            epithelial_value=epi_sh,
            stromal_value=fib_sh,
            epi_minus_stroma_or_ratio=epi_sh / fib_sh if fib_sh > 0 else np.nan,
            epi_gt_stroma_count=f"all_stroma={str_sh:.3f}; nonsinglet={float(g.loc['non_singlet_or_unclassified','mol_share']):.3f}",
            p_value=np.nan,
            extra_stat=f"rel_dens_epi={epi_d:.2f}x; rel_dens_fib={fib_d:.2f}x; rel_dens_allstroma={str_d:.2f}x",
        ))

    unified_df = pd.DataFrame(unified_rows)
    unified_df.to_csv(OUT / "module2_spatial_fibro.tsv", sep="\t", index=False)

    print("\n=== MODULE 2A: GEOMX WTA (10 CRC PATIENTS, STRICT FROZEN) ===")
    gshow = geomx_stats[(geomx_stats.mapping_mode == "strict_frozen") & (geomx_stats.metric.isin(["mean_log2_q3", "frac_above_LOQ", "midrank_pct"]))]
    print(gshow[["signature", "genes_covered", "metric", "panck_pos_pat_median", "panck_neg_pat_median",
                 "pat_diff_pos_minus_neg_median", "pat_n_pos_gt_neg", "pat_wilcoxon_p",
                 "roi_n_pos_gt_neg", "n_matched_roi_pairs", "roi_wilcoxon_p", "pat_spearman_rho"]].round(4).to_string(index=False))

    print("\n=== MODULE 2A SENSITIVITY: ALIAS-EXPANDED GEOMX ===")
    gexp = geomx_stats[(geomx_stats.mapping_mode == "alias_expanded") & (geomx_stats.metric.isin(["mean_log2_q3", "frac_above_LOQ", "midrank_pct"]))]
    if len(gexp):
        print(gexp[["signature", "genes_covered", "metric", "panck_pos_pat_median", "panck_neg_pat_median",
                    "pat_diff_pos_minus_neg_median", "pat_n_pos_gt_neg", "pat_wilcoxon_p"]].round(4).to_string(index=False))

    print("\n=== MODULE 2B: VISIUM HD 8 um (P1CRC, P2CRC, P5CRC) ===")
    vsub = vis_df[vis_df.category.isin(["epithelial_singlet", "tumor_singlet", "fibroblast_singlet", "all_stroma_singlet", "non_singlet_or_unclassified"])]
    piv_v = vsub.pivot_table(index=["signature", "patient"], columns="category", values="mol_share")[
        ["epithelial_singlet", "tumor_singlet", "fibroblast_singlet", "all_stroma_singlet", "non_singlet_or_unclassified"]
    ]
    print("Molecular shares (all in-tissue 8 um bins in denominator):")
    print(piv_v.mul(100).round(2).to_string())

    piv_d = vsub.pivot_table(index=["signature", "patient"], columns="category", values="rel_density")[
        ["epithelial_singlet", "tumor_singlet", "fibroblast_singlet", "all_stroma_singlet"]
    ]
    print("\nRelative UMI density (category vs rest of tissue):")
    print(piv_d.round(2).to_string())

    # Plot Module 2 figure
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.8), dpi=220)
    colors = {"Fibroblast S05": "#C83E37", "Fibroblast S03": "#2B6CB0", "Pan-F-TBRS (CAF)": "#2F855A"}
    sigs_p = ["Fibroblast S05", "Fibroblast S03", "Pan-F-TBRS (CAF)"]

    # Panel A: GeoMx paired PanCK+ vs PanCK- mean log2(1+Q3) across 10 CRC patients
    ax = axes[0]
    p_strict = geomx_pat[geomx_pat.mapping_mode == "strict_frozen"]
    x_offsets = {"Fibroblast S05": 0.0, "Fibroblast S03": 2.2, "Pan-F-TBRS (CAF)": 4.4}
    for sig in sigs_p:
        sub = p_strict[p_strict.signature == sig].pivot(index="patient", columns="mask", values="median_mean_log2_q3")
        x0 = x_offsets[sig]
        for pat in sub.index:
            ax.plot([x0, x0 + 0.8], [sub.loc[pat, "PanCK+"], sub.loc[pat, "PanCK-"]],
                    color=colors[sig], alpha=0.45, lw=1.2)
        ax.scatter(np.full(len(sub), x0), sub["PanCK+"], color=colors[sig], s=32, zorder=3, edgecolors="white", lw=0.5)
        ax.scatter(np.full(len(sub), x0 + 0.8), sub["PanCK-"], color=colors[sig], s=32, marker="s", zorder=3, edgecolors="white", lw=0.5)
        ax.plot([x0, x0 + 0.8], [sub["PanCK+"].median(), sub["PanCK-"].median()], color="black", lw=2.2, zorder=4)
    ax.set_xticks([0.0, 0.8, 2.2, 3.0, 4.4, 5.2])
    ax.set_xticklabels(["PanCK+\n(S05)", "PanCK−\n(S05)", "PanCK+\n(S03)", "PanCK−\n(S03)", "PanCK+\n(TBRS)", "PanCK−\n(TBRS)"], fontsize=8)
    ax.set_ylabel("Patient median mean log2(1 + Q3)", fontsize=9.5)
    ax.set_title("A. GeoMx WTA (10 CRC patients)\nPanCK+ Epithelium vs PanCK− Stroma", fontsize=10, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", ls="--", alpha=0.3)

    # Panel B: GeoMx PanCK+ minus PanCK- paired difference (10 patients)
    ax = axes[1]
    diffs = []
    for sig in sigs_p:
        sub = p_strict[p_strict.signature == sig].pivot(index="patient", columns="mask", values="median_mean_log2_q3")
        diffs.append((sub["PanCK+"] - sub["PanCK-"]).to_numpy())
    bp = ax.boxplot(diffs, positions=[0, 1, 2], widths=0.45, patch_artist=True, showfliers=False,
                    medianprops=dict(color="black", lw=2.0))
    for patch, sig in zip(bp["boxes"], sigs_p):
        patch.set_facecolor(colors[sig])
        patch.set_alpha(0.65)
    for i, (arr, sig) in enumerate(zip(diffs, sigs_p)):
        jitter = np.linspace(-0.1, 0.1, len(arr))
        ax.scatter(i + jitter, arr, color=colors[sig], edgecolors="black", lw=0.5, s=28, zorder=4)
    ax.axhline(0, color="black", ls="--", lw=1.1)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["Fibroblast\nS05", "Fibroblast\nS03", "Pan-F-TBRS\n(CAF)"], fontsize=9)
    ax.set_ylabel("Paired Δ log2(1 + Q3): PanCK+ minus PanCK−", fontsize=9.5)
    ax.set_title("B. Epithelial vs Stromal Direction\n(>0 = Epithelial, <0 = Stromal)", fontsize=10, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", ls="--", alpha=0.3)

    # Panel C: Visium HD 8 um molecular shares (Epithelial singlet vs Fibroblast singlet vs Other Stroma)
    ax = axes[2]
    x_pos = np.arange(3)
    width = 0.24
    for s_i, sig in enumerate(sigs_p):
        sub = vis_df[(vis_df.signature == sig)].pivot(index="patient", columns="category", values="mol_share").loc[["P1CRC", "P2CRC", "P5CRC"]]
        epi_vals = sub["epithelial_singlet"].to_numpy() * 100
        fib_vals = sub["fibroblast_singlet"].to_numpy() * 100
        pos = x_pos + (s_i - 1) * width
        ax.bar(pos, epi_vals, width=width * 0.9, color=colors[sig], alpha=0.85,
               label=f"{sig} (Epi singlet)")
        ax.bar(pos, -fib_vals, width=width * 0.9, color=colors[sig], alpha=0.35, hatch="///", edgecolor=colors[sig])
    ax.axhline(0, color="black", lw=1.0)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(["P1CRC", "P2CRC", "P5CRC"], fontsize=9.5)
    ax.set_ylabel("Raw UMI share (%)  [+Epithelial / −Fibroblast]", fontsize=9)
    ax.set_title("C. Visium HD 8 µm (3 CRC Sections)\nEpithelial (+) vs Fibroblast (−) Singlet Share", fontsize=10, fontweight="bold")
    ax.legend(frameon=False, fontsize=7.5, loc="upper right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", ls="--", alpha=0.3)

    plt.tight_layout()
    fig.savefig(OUT / "module2_spatial_fibro.png", dpi=220)
    plt.close(fig)
    print(f"\nSaved Module 2 outputs to {OUT}", flush=True)


if __name__ == "__main__":
    main()
