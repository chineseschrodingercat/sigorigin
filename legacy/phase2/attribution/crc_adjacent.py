"""Evaluate the within-person blood, adjacent mucosa and tumor source gradient."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import binomtest

HERE = Path(__file__).resolve().parent
PAIRED = HERE.parents[1] / "phase1/paired"
sys.path.insert(0, str(PAIRED))
from paired_ifn import IFN

rows = pd.read_csv(PAIRED / "lineage_counts.tsv", sep="\t").query("cohort == 'CRC'").copy()
rows["target"] = rows[IFN].sum(axis=1)
rows["background"] = rows.total_umi - rows.target
by_tissue = rows.groupby(["patient", "tissue"])[["background", "target", "cells"]].sum()
neut = rows.loc[rows.lineage.eq("Neutrophil")].set_index(["patient", "tissue"])[by_tissue.columns]
assert not neut.index.has_duplicates
neut = neut.reindex(by_tissue.index, fill_value=0)
rest = by_tissue - neut
numbers = pd.DataFrame({
    "fraction": neut.target / by_tissue.target,
    "background_fraction": neut.background / by_tissue.background,
    "density_ratio": ((neut.target / neut.background) / (rest.target / rest.background)),
    "neutrophil_cells": neut.cells,
})
numbers.to_csv(HERE / "crc_adjacent_by_tissue.tsv", sep="\t")
selected = pd.read_csv(PAIRED / "comparator_panel_sources.tsv", sep="\t").query("cohort == 'CRC'")
main = set(selected.patient)
assert len(main) == 11 and by_tissue.index.get_level_values("patient").nunique() == 12
wide = numbers.unstack("tissue")
restricted = wide.neutrophil_cells[["normal", "tumor"]].min(axis=1).ge(25)


def fraction(alpha, ratio):
    return alpha*ratio / (1 - alpha + alpha*ratio)


parts = []
for start, end in (("blood", "normal"), ("normal", "tumor"), ("blood", "tumor")):
    a, b = wide.background_fraction[[start, end]].T.values
    c, d = wide.density_ratio[[start, end]].T.values
    initial, final = wide.fraction[[start, end]].T.values
    composition = ((fraction(b, c)-initial) + (final-fraction(a, d))) / 2
    relative_density = ((fraction(a, d)-initial) + (final-fraction(b, c))) / 2
    complete = np.isfinite(composition+relative_density)
    assert np.allclose((composition+relative_density)[complete], (final-initial)[complete])
    parts.append(pd.DataFrame({"start": start, "end": end, "fraction_change": final-initial,
                               "composition_contribution": composition, "density_contribution": relative_density},
                              index=wide.index))
parts = pd.concat(parts).reset_index()
parts.to_csv(HERE / "crc_adjacent_paired.tsv", sep="\t", index=False)
stats = []
for label, include in {"main": main, "all_paired": set(wide.index),
                       "at_least_25_neut_per_tissue": main & set(restricted[restricted].index)}.items():
    for tissue, group in numbers[numbers.index.get_level_values("patient").isin(include)].groupby(level="tissue"):
        stats.append({"group": label, "tissue": tissue, "n": len(group),
                      **{f"median_{key}": value for key, value in group.median().items()}})
    for (start, end), group in parts.loc[parts.patient.isin(include)].groupby(["start", "end"]):
        diff = group.fraction_change
        k, n = int(diff.gt(0).sum()), int(diff.ne(0).sum())
        stats.append({"group": label, "tissue": f"{start}_to_{end}", "n": len(group),
                      "n_density_estimable": int(group.density_contribution.notna().sum()),
                      "n_increase": k, "sign_test_p": binomtest(k, n).pvalue if n else np.nan,
                      **{f"median_{key}": value for key, value in group.select_dtypes("number").median().items()}})
summary = pd.DataFrame(stats)
summary.to_csv(HERE / "crc_adjacent_summary.tsv", sep="\t", index=False)
print(summary.round(4).to_string(index=False))

panel_by_gene = rows.groupby(["patient", "tissue"])[IFN].sum()
neut_by_gene = rows.loc[rows.lineage.eq("Neutrophil")].set_index(["patient", "tissue"])[IFN]
neut_by_gene = neut_by_gene.reindex(panel_by_gene.index, fill_value=0)
selected_rows = panel_by_gene.index.get_level_values("patient").isin(main)
panel_main = panel_by_gene.loc[selected_rows]
neut_main = neut_by_gene.loc[selected_rows]
per_gene_share = neut_main / panel_main.where(panel_main.gt(0))
available_gene_count = per_gene_share.notna().sum(axis=1)
assert available_gene_count.gt(0).all()
equal_gene_share = per_gene_share.mean(axis=1).unstack("tissue")
same_order = equal_gene_share.blood.gt(equal_gene_share.tumor) & equal_gene_share.tumor.gt(equal_gene_share.normal)
equal_gene_share.assign(blood_above_tumor_above_normal=same_order).to_csv(HERE / "crc_adjacent_equal_gene.tsv", sep="\t")
omissions = []
for gene in IFN:
    pooled = (neut_main.drop(columns=gene).sum(axis=1) / panel_main.drop(columns=gene).sum(axis=1)).unstack("tissue")
    ordered = pooled.blood.gt(pooled.tumor) & pooled.tumor.gt(pooled.normal)
    omissions.append({"omitted": gene, "ordered": int(ordered.sum()), "n": len(ordered)})
pd.DataFrame(omissions).to_csv(HERE / "crc_adjacent_leave_one_gene.tsv", sep="\t", index=False)
print("Equal weight per available gene:", equal_gene_share.median().round(5).to_dict(),
      "full order n=", int(same_order.sum()),
      "fewest ordered when omitting a gene n=", min(result["ordered"] for result in omissions),
      "range of detected genes per sample:", [int(available_gene_count.min()), int(available_gene_count.max())])
print("Adjacent target counts in neutrophils:",
      neut_main.xs("normal", level="tissue").sum(axis=1).sort_values().tolist())
