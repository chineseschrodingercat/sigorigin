import os
"""Module 1: Pure cancer cell model validation of EcoTyper Fibroblast S05 vs
high-fidelity stromal controls (Fibroblast S03, Pan-F-TBRS) in:
  - DepMap 24Q4 (n=1,329 solid tumor cell lines, zero fibroblasts)
  - BCM Breast Cancer PDX (n=52 untreated models, pure human Xenome-sorted reads)

Strictly read-only access to data/ and source code/.
All outputs written exclusively to data/fibroblast_s05_validation/.
"""
from pathlib import Path
import gzip
import re
import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon, spearmanr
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
RAW_CL = DATA / "clinical_and_mechanism_audit" / "cell_lines" / "raw"
MEM_PATH = (
    DATA / "clinical_pancohort_benchmark" / "source_fidelity_28sigs_membership.tsv"
    if (DATA / "clinical_pancohort_benchmark" / "source_fidelity_28sigs_membership.tsv").exists()
    else CODE / "clinical_pancohort_benchmark" / "source_fidelity_28sigs_membership.tsv"
)
OUT = DATA / "fibroblast_s05_validation"
OUT.mkdir(parents=True, exist_ok=True)


def load_signatures():
    mem = pd.read_table(MEM_PATH)
    sigs = {s: g["gene"].tolist() for s, g in mem.groupby("signature", sort=False)}
    return sigs


def map_genes_strict_and_alias(gene_list, available_index):
    """Map gene symbols strictly first; also report recoverable dot/HGNC aliases separately."""
    avail = set(available_index)
    # Known exact HGNC aliases for the frozen EcoTyper/Pan-F-TBRS panels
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
    strict_hits = []
    seen_strict = set()
    for g in gene_list:
        if g in avail and g not in seen_strict:
            strict_hits.append(g)
            seen_strict.add(g)

    expanded_hits = []
    seen_exp = set()
    alias_used = {}
    for g in gene_list:
        if g in avail:
            if g not in seen_exp:
                expanded_hits.append(g)
                seen_exp.add(g)
        elif g in alias_map and alias_map[g] in avail:
            mapped = alias_map[g]
            alias_used[g] = mapped
            if mapped not in seen_exp:
                expanded_hits.append(mapped)
                seen_exp.add(mapped)

    missing_strict = [g for g in gene_list if g not in avail]
    missing_expanded = [g for g in gene_list if g not in avail and not (g in alias_map and alias_map[g] in avail)]
    return strict_hits, expanded_hits, alias_used, missing_strict, missing_expanded


def load_depmap():
    """Exact same filtering as source code/clinical_and_mechanism_audit/cell_lines/analyze_models.py."""
    models = pd.read_csv(RAW_CL / "Model.csv", index_col="ModelID")
    expr = pd.read_csv(RAW_CL / "OmicsExpressionProteinCodingGenesTPMLogp1.csv", index_col=0)
    assert models.index.is_unique and expr.index.is_unique and expr.index.isin(models.index).all()
    info = models.loc[expr.index, ["CellLineName", "ModelType", "OncotreeLineage", "OncotreePrimaryDisease", "PatientID"]].copy()
    excluded = np.select(
        [
            info.ModelType.ne("Cell Line"),
            info.OncotreeLineage.isin(["Lymphoid", "Myeloid", "B lymphoblast"]),
            info.OncotreePrimaryDisease.eq("Non-Cancerous"),
            info.OncotreeLineage.isna() | info.OncotreePrimaryDisease.isna(),
        ],
        ["not a cell line", "haematological lineage", "non-cancerous", "missing lineage or disease"],
        default="included",
    )
    info = info[excluded == "included"].copy()
    expr = expr.loc[info.index].T
    symbols = expr.index.str.extract(r"^(.*) \(\d+\)$", expand=False)
    assert symbols.notna().all()
    expr.index = symbols
    expr = expr.groupby(level=0, sort=False).mean()
    assert len(info) == 1329, f"Expected 1329 DepMap solid cancer lines, got {len(info)}"
    return expr, info


def load_pdx():
    """Exact same filtering & log2(1+CPM) as source code/clinical_and_mechanism_audit/cell_lines/analyze_models.py."""
    raw_counts = pd.read_csv(RAW_CL / "GSE183187_BCM_PDX_RNAseq_RSEM_ExpectedCounts.txt.gz", sep="\t", index_col=0)
    with gzip.open(RAW_CL / "GSE183187_family.soft.gz", "rt") as handle:
        blocks = re.split(r"\^SAMPLE = ", handle.read())[1:]
    included = {}
    for block in blocks:
        title = re.search(r"^!Sample_title = (.+)$", block, re.MULTILINE)[1].strip()
        if not title.startswith("Patient Derived Xenograft model "):
            continue
        model = title.removeprefix("Patient Derived Xenograft model ")
        assert "Xenome v1.0.1" in block and "hg38 and mm10 reference genomes respectively" in block
        assert "!Sample_characteristics_ch1 = treatment: untreated" in block
        subtype = re.search(r"^!Sample_characteristics_ch1 = tumor subtype: (.+)$", block, re.MULTILINE)[1].strip()
        included[model] = {"GSM": block.splitlines()[0], "subtype": subtype}
    meta = pd.DataFrame.from_dict(included, orient="index")
    meta = meta.loc[meta.index.isin(raw_counts.columns)].sort_index()
    c = raw_counts.loc[:, meta.index].groupby(level=0, sort=False).sum()
    data = np.log2(1.0 + c.div(c.sum(), axis=1) * 1e6)
    assert len(meta) == 52, f"Expected 52 untreated PDX models, got {len(meta)}"
    return data, meta


def compute_midrank_percentile_matrix(expr_df):
    """Within-specimen midrank percentile across all genes in the expression matrix (0 to 1)."""
    # rankdata along axis=0 (genes within each sample), average ties, divided by n_genes
    arr = expr_df.to_numpy(dtype=float)
    n_genes = arr.shape[0]
    pct = np.empty_like(arr, dtype=float)
    for j in range(arr.shape[1]):
        pct[:, j] = rankdata(arr[:, j], method="average") / float(n_genes)
    return pd.DataFrame(pct, index=expr_df.index, columns=expr_df.columns)


def evaluate_dataset(name, unit, expr_df, meta_df, sigs):
    pct_df = compute_midrank_percentile_matrix(expr_df)
    target_sigs = ["Fibroblast S05", "Fibroblast S03", "Pan-F-TBRS (CAF)", "NeutIFN-15", "ISG.RS"]

    summary_rows = []
    model_scores = pd.DataFrame(index=meta_df.index)
    gene_tables = {}
    coverage_info = {}

    for sig in target_sigs:
        glist = sigs[sig]
        strict_hits, exp_hits, alias_used, miss_strict, miss_exp = map_genes_strict_and_alias(glist, expr_df.index)
        coverage_info[sig] = dict(
            total_list=len(glist),
            strict_n=len(strict_hits),
            expanded_n=len(exp_hits),
            alias_used=alias_used,
            missing_strict=miss_strict,
            missing_expanded=miss_exp,
        )
        # Evaluate BOTH strict (exact frozen symbol match) and alias-expanded (for sensitivity check)
        for mode_label, hits in [("strict_frozen", strict_hits), ("alias_expanded", exp_hits)]:
            sub_expr = expr_df.loc[hits]  # genes x models
            sub_pct = pct_df.loc[hits]
            ge1 = sub_expr.ge(1.0)  # >= 1 TPM or >= 1 CPM
            gt0 = sub_expr.gt(0.0)
            frac_ge1 = ge1.mean(axis=0)
            n_ge1 = ge1.sum(axis=0)
            frac_gt0 = gt0.mean(axis=0)
            mean_log = sub_expr.mean(axis=0)
            med_log = sub_expr.median(axis=0)
            mean_pct = sub_pct.mean(axis=0)

            if mode_label == "strict_frozen":
                model_scores[f"{sig}__frac_ge1"] = frac_ge1
                model_scores[f"{sig}__n_ge1"] = n_ge1
                model_scores[f"{sig}__mean_log2p1"] = mean_log
                model_scores[f"{sig}__midrank_pct"] = mean_pct

            summary_rows.append(dict(
                dataset=name,
                unit=unit,
                n_models=expr_df.shape[1],
                n_background_genes=expr_df.shape[0],
                signature=sig,
                mapping_mode=mode_label,
                genes_in_list=len(glist),
                genes_covered=len(hits),
                coverage_frac=len(hits) / len(glist),
                median_frac_ge1=float(frac_ge1.median()),
                q25_frac_ge1=float(frac_ge1.quantile(0.25)),
                q75_frac_ge1=float(frac_ge1.quantile(0.75)),
                median_n_ge1=float(n_ge1.median()),
                q25_n_ge1=float(n_ge1.quantile(0.25)),
                q75_n_ge1=float(n_ge1.quantile(0.75)),
                median_frac_gt0=float(frac_gt0.median()),
                median_mean_log2p1=float(mean_log.median()),
                q25_mean_log2p1=float(mean_log.quantile(0.25)),
                q75_mean_log2p1=float(mean_log.quantile(0.75)),
                median_midrank_pct=float(mean_pct.median()),
                q25_midrank_pct=float(mean_pct.quantile(0.25)),
                q75_midrank_pct=float(mean_pct.quantile(0.75)),
            ))

            if mode_label == "strict_frozen" and sig in ("Fibroblast S05", "Fibroblast S03", "Pan-F-TBRS (CAF)"):
                gtab = pd.DataFrame({
                    "dataset": name,
                    "signature": sig,
                    "gene": hits,
                    "n_models": expr_df.shape[1],
                    "n_ge_1": ge1.sum(axis=1).values,
                    "frac_ge_1": ge1.mean(axis=1).values,
                    "frac_gt_0": gt0.mean(axis=1).values,
                    "median_log2p1": sub_expr.median(axis=1).values,
                    "mean_log2p1": sub_expr.mean(axis=1).values,
                    "median_midrank_pct": sub_pct.median(axis=1).values,
                })
                gene_tables[sig] = gtab

    # Paired Wilcoxon tests comparing Fibroblast S05 vs Fibroblast S03 and vs Pan-F-TBRS
    paired_rows = []
    for comp in ["Fibroblast S03", "Pan-F-TBRS (CAF)", "NeutIFN-15"]:
        for metric in ["frac_ge1", "mean_log2p1", "midrank_pct"]:
            x = model_scores[f"Fibroblast S05__{metric}"].to_numpy(float)
            y = model_scores[f"{comp}__{metric}"].to_numpy(float)
            diff = x - y
            w_stat, w_p = wilcoxon(x, y, alternative="two-sided")
            # Exact log10(p) via normal approximation when p underflows to 0.0
            n_nz = int(np.sum(diff != 0))
            ranks = rankdata(np.abs(diff[diff != 0]))
            w_pos = float(np.sum(ranks[diff[diff != 0] > 0]))
            mu_w = n_nz * (n_nz + 1) / 4.0
            sd_w = np.sqrt(n_nz * (n_nz + 1) * (2 * n_nz + 1) / 24.0)
            z_w = (w_pos - mu_w) / sd_w if sd_w > 0 else np.nan
            paired_rows.append(dict(
                dataset=name,
                comparison=f"Fibroblast S05 vs {comp}",
                metric=metric,
                n_models=len(x),
                s05_median=float(np.median(x)),
                comp_median=float(np.median(y)),
                median_paired_diff=float(np.median(diff)),
                q25_paired_diff=float(np.quantile(diff, 0.25)),
                q75_paired_diff=float(np.quantile(diff, 0.75)),
                n_s05_gt_comp=int(np.sum(diff > 0)),
                frac_s05_gt_comp=float(np.mean(diff > 0)),
                wilcoxon_stat=float(w_stat),
                wilcoxon_p=float(w_p),
                wilcoxon_z_approx=float(z_w),
                spearman_rho=float(spearmanr(x, y).statistic),
            ))

    return pd.DataFrame(summary_rows), pd.DataFrame(paired_rows), model_scores, gene_tables, coverage_info


def main():
    sigs = load_signatures()

    print("Loading DepMap 24Q4 (1,329 solid tumor cell lines)...", flush=True)
    dm_expr, dm_meta = load_depmap()
    print(f"  DepMap shape: {dm_expr.shape}, lineages: {dm_meta.OncotreeLineage.nunique()}", flush=True)

    print("Loading BCM Breast PDX (52 untreated models, pure human reads)...", flush=True)
    pdx_expr, pdx_meta = load_pdx()
    print(f"  PDX shape: {pdx_expr.shape}", flush=True)

    dm_sum, dm_pair, dm_scores, dm_gtabs, dm_cov = evaluate_dataset("DepMap_24Q4", "log2(1+TPM)", dm_expr, dm_meta, sigs)
    pdx_sum, pdx_pair, pdx_scores, pdx_gtabs, pdx_cov = evaluate_dataset("PDX_GSE183187", "log2(1+CPM)", pdx_expr, pdx_meta, sigs)

    # Check Fibroblast S05 gene overlaps with IFN / fibroblast signatures
    s05_set = set(sigs["Fibroblast S05"])
    s03_set = set(sigs["Fibroblast S03"])
    tbrs_set = set(sigs["Pan-F-TBRS (CAF)"])
    n15_set = set(sigs["NeutIFN-15"])
    isg_set = set(sigs["ISG.RS"])
    ifng6_set = set(sigs["IFN-gamma-6"])
    gep_set = set(sigs["Ayers 18-gene GEP"])

    print("\n=== OVERLAP CHECK: Fibroblast S05 (47 genes) vs OTHER SIGNATURES ===")
    for label, oset in [
        ("NeutIFN-15", n15_set),
        ("ISG.RS", isg_set),
        ("IFN-gamma-6", ifng6_set),
        ("Ayers 18-gene GEP", gep_set),
        ("Fibroblast S03", s03_set),
        ("Pan-F-TBRS (CAF)", tbrs_set),
    ]:
        ov = sorted(s05_set & oset)
        print(f"  Overlap with {label:20s}: {len(ov)} genes {ov}")

    print("\n=== GENE COVERAGE DIAGNOSTICS ===")
    for dname, cov in [("DepMap_24Q4", dm_cov), ("PDX_GSE183187", pdx_cov)]:
        print(f"[{dname}]")
        for sig in ["Fibroblast S05", "Fibroblast S03", "Pan-F-TBRS (CAF)"]:
            c = cov[sig]
            print(f"  {sig:18s}: strict={c['strict_n']}/{c['total_list']}, expanded={c['expanded_n']}/{c['total_list']}, aliases={c['alias_used']}")
            if sig == "Fibroblast S05":
                print(f"    missing_strict:   {c['missing_strict']}")
                print(f"    missing_expanded: {c['missing_expanded']}")

    all_sum = pd.concat([dm_sum, pdx_sum], ignore_index=True)
    all_pair = pd.concat([dm_pair, pdx_pair], ignore_index=True)

    # Save main module1 TSV (summary + paired stats in separate cleanly named files plus main combined summary)
    all_sum.to_csv(OUT / "module1_depmap_pdx_fibro.tsv", sep="\t", index=False)
    all_pair.to_csv(OUT / "module1_depmap_pdx_paired_tests.tsv", sep="\t", index=False)
    dm_meta.join(dm_scores).to_csv(OUT / "module1_depmap_per_model.tsv", sep="\t", index_label="ModelID")
    pdx_meta.join(pdx_scores).to_csv(OUT / "module1_pdx_per_model.tsv", sep="\t", index_label="model")

    # Per-gene table for Fibroblast S05 across DepMap & PDX (showing all 47 genes including uncovered ones)
    s05_gene_rows = []
    dm_s05_g = dm_gtabs["Fibroblast S05"].set_index("gene")
    pdx_s05_g = pdx_gtabs["Fibroblast S05"].set_index("gene")
    for g in sigs["Fibroblast S05"]:
        row = dict(gene=g)
        if g in dm_s05_g.index:
            row["depmap_present"] = True
            row["depmap_frac_ge1"] = float(dm_s05_g.loc[g, "frac_ge_1"])
            row["depmap_median_log2p1"] = float(dm_s05_g.loc[g, "median_log2p1"])
            row["depmap_median_pct"] = float(dm_s05_g.loc[g, "median_midrank_pct"])
        else:
            row["depmap_present"] = False
            row["depmap_frac_ge1"] = np.nan
            row["depmap_median_log2p1"] = np.nan
            row["depmap_median_pct"] = np.nan
        if g in pdx_s05_g.index:
            row["pdx_present"] = True
            row["pdx_frac_ge1"] = float(pdx_s05_g.loc[g, "frac_ge_1"])
            row["pdx_median_log2p1"] = float(pdx_s05_g.loc[g, "median_log2p1"])
            row["pdx_median_pct"] = float(pdx_s05_g.loc[g, "median_midrank_pct"])
        else:
            row["pdx_present"] = False
            row["pdx_frac_ge1"] = np.nan
            row["pdx_median_log2p1"] = np.nan
            row["pdx_median_pct"] = np.nan
        s05_gene_rows.append(row)
    s05_gene_df = pd.DataFrame(s05_gene_rows).sort_values("depmap_frac_ge1", ascending=False, na_position="last")
    s05_gene_df.to_csv(OUT / "module1_fibroblast_s05_genes.tsv", sep="\t", index=False)

    # Also DepMap by lineage summary (epithelial/carcinoma vs non-epithelial lineages)
    dm_full = dm_meta.join(dm_scores)
    lin_rows = []
    for lin, grp in dm_full.groupby("OncotreeLineage", sort=True):
        lin_rows.append(dict(
            lineage=lin,
            n_models=len(grp),
            s05_med_frac_ge1=float(grp["Fibroblast S05__frac_ge1"].median()),
            s03_med_frac_ge1=float(grp["Fibroblast S03__frac_ge1"].median()),
            tbrs_med_frac_ge1=float(grp["Pan-F-TBRS (CAF)__frac_ge1"].median()),
            s05_med_log2p1=float(grp["Fibroblast S05__mean_log2p1"].median()),
            s03_med_log2p1=float(grp["Fibroblast S03__mean_log2p1"].median()),
            s05_med_pct=float(grp["Fibroblast S05__midrank_pct"].median()),
            s03_med_pct=float(grp["Fibroblast S03__midrank_pct"].median()),
            frac_s05_gt_s03_log=float((grp["Fibroblast S05__mean_log2p1"] > grp["Fibroblast S03__mean_log2p1"]).mean()),
        ))
    lin_df = pd.DataFrame(lin_rows).sort_values("n_models", ascending=False)
    lin_df.to_csv(OUT / "module1_depmap_by_lineage.tsv", sep="\t", index=False)

    # Donor-deduplicated DepMap sensitivity check
    dm_donor = dm_full.dropna(subset=["PatientID"]).groupby("PatientID")[[
        "Fibroblast S05__frac_ge1", "Fibroblast S03__frac_ge1",
        "Fibroblast S05__mean_log2p1", "Fibroblast S03__mean_log2p1",
        "Fibroblast S05__midrank_pct", "Fibroblast S03__midrank_pct",
    ]].median()
    w_d_p = wilcoxon(dm_donor["Fibroblast S05__mean_log2p1"], dm_donor["Fibroblast S03__mean_log2p1"]).pvalue

    print("\n=== MODULE 1 SUMMARY TABLE (STRICT FROZEN & ALIAS-EXPANDED) ===")
    print(all_sum[["dataset", "signature", "mapping_mode", "genes_covered", "genes_in_list",
                   "median_frac_ge1", "q25_frac_ge1", "q75_frac_ge1",
                   "median_mean_log2p1", "median_midrank_pct"]].round(4).to_string(index=False))

    print("\n=== MODULE 1 PAIRED WILCOXON TESTS (STRICT FROZEN) ===")
    print(all_pair[["dataset", "comparison", "metric", "s05_median", "comp_median",
                    "median_paired_diff", "n_s05_gt_comp", "frac_s05_gt_comp",
                    "wilcoxon_p", "wilcoxon_z_approx", "spearman_rho"]].round(4).to_string(index=False))

    print(f"\nDonor-deduplicated DepMap sensitivity (n={len(dm_donor)} unique known donors):")
    print(f"  S05 median mean_log2p1 = {dm_donor['Fibroblast S05__mean_log2p1'].median():.4f} vs S03 = {dm_donor['Fibroblast S03__mean_log2p1'].median():.4f}, "
          f"S05 > S03 in {(dm_donor['Fibroblast S05__mean_log2p1'] > dm_donor['Fibroblast S03__mean_log2p1']).sum()}/{len(dm_donor)}, Wilcoxon P = {w_d_p:.3e}")

    print("\n=== TOP 25 Fibroblast S05 GENES IN DEPMAP (ZERO FIBROBLASTS) ===")
    print(s05_gene_df.head(25).round(3).to_string(index=False))

    print("\n=== DEPMAP BY TOP 15 LINEAGES ===")
    print(lin_df.head(15).round(3).to_string(index=False))

    # Plot Module 1 comparison figure
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.2), dpi=220)
    colors = {"Fibroblast S05": "#C83E37", "Fibroblast S03": "#2B6CB0", "Pan-F-TBRS (CAF)": "#2F855A"}
    sigs_plot = ["Fibroblast S05", "Fibroblast S03", "Pan-F-TBRS (CAF)"]
    short_labels = ["Fibroblast\nS05", "Fibroblast\nS03\n(CAF ctrl)", "Pan-F-TBRS\n(CAF ctrl)"]

    for row_i, (dlabel, sc_df, unit_lbl) in enumerate([
        (f"DepMap 24Q4 Solid Tumor Cell Lines (n = {len(dm_scores)})", dm_scores, "TPM ≥ 1"),
        (f"Breast Cancer PDX Human Reads (n = {len(pdx_scores)})", pdx_scores, "Human CPM ≥ 1"),
    ]):
        for col_i, (metric, ylabel) in enumerate([
            ("frac_ge1", f"Fraction of covered genes ({unit_lbl})"),
            ("mean_log2p1", "Mean expression log2(1 + TPM/CPM)"),
            ("midrank_pct", "Within-model midrank percentile"),
        ]):
            ax = axes[row_i, col_i]
            data_list = [sc_df[f"{s}__{metric}"].to_numpy() for s in sigs_plot]
            parts = ax.violinplot(data_list, positions=[0, 1, 2], showmeans=False, showmedians=False, showextrema=False, widths=0.7)
            for pc, s in zip(parts["bodies"], sigs_plot):
                pc.set_facecolor(colors[s])
                pc.set_alpha(0.30)
                pc.set_edgecolor(colors[s])
                pc.set_linewidth(1.0)
            bp = ax.boxplot(data_list, positions=[0, 1, 2], widths=0.26, patch_artist=True,
                            showfliers=False, medianprops=dict(color="black", lw=1.8))
            for patch, s in zip(bp["boxes"], sigs_plot):
                patch.set_facecolor(colors[s])
                patch.set_alpha(0.75)
            for idx_x, arr in enumerate(data_list):
                med = np.median(arr)
                ax.text(idx_x, med, f"{med:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75))
            ax.set_xticks([0, 1, 2])
            ax.set_xticklabels(short_labels, fontsize=9)
            ax.set_ylabel(ylabel, fontsize=9)
            if col_i == 0:
                ax.set_ylim(-0.03, 1.08)
            elif col_i == 2:
                ax.set_ylim(0.15, 0.90)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.grid(axis="y", ls="--", alpha=0.3)
            if col_i == 1:
                ax.set_title(dlabel, fontsize=10.5, fontweight="bold", pad=8)

    fig.suptitle("Module 1: Pure Cancer Cell Autonomous Expression (Zero Fibroblasts)\nEcoTyper Fibroblast S05 vs Canonical Stromal Controls", fontsize=12, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT / "module1_depmap_pdx_fibro.png", dpi=220)
    plt.close(fig)
    print(f"\nSaved Module 1 outputs to {OUT}", flush=True)


if __name__ == "__main__":
    main()
