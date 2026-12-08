"""Summarize paired changes from Brown et al.'s tagged immune-cell libraries."""

from pathlib import Path
import gzip

import numpy as np
import pandas as pd
from scipy.stats import binomtest


folder = Path(__file__).resolve().parent
counts = pd.read_csv(folder / "bladder_source_counts.tsv", sep="\t")
scores = pd.read_csv(folder / "bladder_rank_and_comparators.tsv", sep="\t")
keys = ["qc", "rule", "accession", "compartment"]
samples = counts.merge(scores, on=keys, validate="one_to_one")
samples["eligible"] = samples.n_neut.ge(25) & samples.n_other_myeloid.ge(25)
samples["panel_neut_share"] = samples.panel_neut / samples.panel_total
samples["neut_rna_share"] = samples.neut_rna / samples.total_rna
samples["neut_cpm"] = 1e6 * samples.panel_neut / samples.neut_rna
samples["rest_cpm"] = 1e6 * (samples.panel_total - samples.panel_neut) / (samples.total_rna - samples.neut_rna)

metrics = [
    "panel_neut_share", "neut_rna_share", "equal_rna_neut_share", "neut_cpm", "rest_cpm",
    "phi_n_share", "alpha_n_share", "gamma_n_share",
]
columns = ["eligible", "n_total", "n_neut", "n_other_myeloid", *metrics]
pairs = samples.pivot(
    index=["qc", "rule", "accession"], columns="compartment", values=columns
)
pairs.columns = ["_".join(column) for column in pairs.columns]
geo_rows = []
with gzip.open(folder / "GSE322495_family.soft.gz", "rt", encoding="utf8") as source:
    for line in source:
        if line.startswith("!Sample_geo_accession = "):
            accession = line.strip().split(" = ", 1)[1]
        if line.startswith("!Sample_characteristics_ch1 = sample group: "):
            geo_rows.append((accession, line.strip().split("sample group: ", 1)[1]))
geo_groups = pd.DataFrame(geo_rows, columns=["accession", "bcg_group"])
assert len(geo_groups) == geo_groups["accession"].nunique() == 21
group_map = geo_groups.set_index("accession")["bcg_group"]
pairs["bcg_group"] = pairs.index.get_level_values("accession").map(group_map)
assert pairs["bcg_group"].notna().all()
pairs.to_csv(folder / "bladder_source_pairs.tsv", sep="\t")

rng = np.random.default_rng(20261122)
rows = []
for (qc, rule), subset in pairs.groupby(level=["qc", "rule"]):
    eligible = subset[subset["eligible_blood"] & subset["eligible_tissue"]]
    n = len(eligible)
    ids = rng.integers(0, n, size=(10_000, n))
    for metric in metrics:
        blood = eligible[f"{metric}_blood"].to_numpy(dtype=float)
        tissue = eligible[f"{metric}_tissue"].to_numpy(dtype=float)
        change = tissue - blood
        reduced = (change < 0).sum()
        increased = (change > 0).sum()
        lo, hi = np.quantile(np.median(change[ids], axis=1), [.025, .975])
        rows.append(dict(
            qc=qc, rule=rule, metric=metric, matched=len(subset), eligible=n,
            blood_median=np.median(blood), tissue_median=np.median(tissue),
            paired_change=np.median(change), change_lo=lo, change_hi=hi,
            blood_gt_tissue=reduced,
            sign_p=binomtest(reduced, reduced + increased).pvalue if reduced + increased else np.nan,
        ))
summary = pd.DataFrame(rows)
summary.to_csv(folder / "bladder_summary.tsv", sep="\t", index=False)
print(scores[["genes", "alpha_genes"]].drop_duplicates().to_string(index=False))
print(summary.query("qc == 'tagged' and rule == 'primary'").round(4).to_string(index=False))

primary_pairs = pairs.loc[("tagged", "primary"), :].copy()
primary_pairs["eligible"] = primary_pairs["eligible_blood"] & primary_pairs["eligible_tissue"]
group_rows = []
for group, subset in primary_pairs.groupby("bcg_group"):
    eligible = subset[subset["eligible"]]
    for metric in ("panel_neut_share", "phi_n_share"):
        blood = eligible[f"{metric}_blood"].to_numpy(dtype=float)
        tissue = eligible[f"{metric}_tissue"].to_numpy(dtype=float)
        change = tissue - blood
        group_rows.append(dict(
            bcg_group=group, metric=metric, matched=len(subset), eligible=len(eligible),
            blood_median=np.median(blood), tissue_median=np.median(tissue),
            paired_change=np.median(change), blood_gt_tissue=(change < 0).sum(),
        ))
group_summary = pd.DataFrame(group_rows)
group_summary.to_csv(folder / "bladder_BCG_group.tsv", sep="\t", index=False)
print(group_summary.round(4).to_string(index=False))
