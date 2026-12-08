"""Test fixed scores on the actual HCT116 and immune RNA mixtures."""
import csv
import gzip
import json
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "phase1/paired"))
from paired_ifn import IFN, NEU

with gzip.open(HERE / "GPL570.annot.gz", "rt", encoding="utf-8") as handle:
    first = next(i for i, line in enumerate(handle) if line.startswith("ID\t"))
    handle.seek(0)
    annotations = pd.read_csv(handle, sep="\t", skiprows=first, usecols=["ID", "Gene symbol"])
platform = annotations[annotations["Gene symbol"].isin([*IFN, *NEU])].set_index("ID")

with gzip.open(HERE / "GSE64385_series_matrix.txt.gz", "rt", encoding="utf-8") as handle:
    fields = (row for row in csv.reader(handle, delimiter="\t") if row)
    masses = {}
    for key, *values in fields:
        if key == "!Sample_geo_accession":
            samples = values
            masses = {sample: {} for sample in samples}
        elif key == "!Sample_title":
            titles = values
        elif key == "!Sample_characteristics_ch1":
            for sample, value in zip(samples, values, strict=True):
                match = re.fullmatch(r"(.+) mrna mass \(ng\): ([.0-9]+)", value)
                if match:
                    masses[sample][match[1]] = float(match[2])
        elif key == "!series_matrix_table_begin":
            break
    assert next(fields) == ["ID_REF", *samples]
    intensities = {}
    for probe, *values in fields:
        if probe == "!series_matrix_table_end":
            break
        if probe in platform.index:
            intensities[probe] = [float(value) for value in values]

assert len(samples) == len(set(samples)) == 12
amount = pd.DataFrame.from_dict(masses, orient="index").loc[samples]
assert amount.shape == (12, 6) and amount.notna().all().all()
pure = amount.hct116.eq(amount.sum(axis=1))
assert pure.sum() == 2 and amount.hct116.eq(10).all()
fractions = amount.div(amount.sum(axis=1), axis=0)
genes = pd.DataFrame.from_dict(intensities, orient="index", columns=samples).join(platform)
by_symbol = genes.groupby("Gene symbol").median().T
assert np.isfinite(by_symbol).all().all() and by_symbol.median().between(2, 16).all()
scores = fractions.copy().assign(title=titles)
report = {}
components = list(fractions.columns.drop("hct116"))
x = np.log2(fractions.loc[~pure, components])
x = (x - x.mean()) / x.std(ddof=0)
design = np.c_[np.ones(len(x)), x]
assert np.linalg.matrix_rank(design) == design.shape[1]
for label, panel in {"NeutIFN15": IFN, "identity_anchors": NEU}.items():
    present = sorted(set(panel)&set(by_symbol))
    assert len(present) >= len(panel)-1
    centered = by_symbol[present] - by_symbol.loc[pure, present].mean()
    scores[label] = centered.mean(axis=1)
    mixture = scores.loc[~pure]
    rank = {c: float(spearmanr(mixture[label], mixture[c]).statistic) for c in components}
    y = mixture[label]
    beta = np.linalg.lstsq(design, (y-y.mean())/y.std(ddof=0), rcond=None)[0][1:]
    loo = [float(spearmanr(z[label], z.neutrophils).statistic) for k in mixture.index for z in [mixture.drop(k)]]
    report[label] = {"genes": present, "rho_with_10_mixtures": rank, "rho_neut_with_HCT116":
                     float(spearmanr(scores[label], scores.neutrophils).statistic),
                     "loo_rho_neut_range": [min(loo), max(loo)], "beta_in_all_lineage_fit": dict(zip(components, beta))}
scores.to_csv(HERE / "mixture_scores.tsv", sep="\t")
(HERE / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps(report, indent=2))
