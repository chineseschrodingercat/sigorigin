"""Check whether the primary paired cohorts also show overall-score covariation."""

from pathlib import Path
from itertools import permutations

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, rankdata, spearmanr


folder = Path(__file__).resolve().parent
source = folder.parents[1] / "phase3/score_bridge/patient_lineage_score_decomposition.tsv"
readouts = pd.read_csv(source, sep="\t")
readouts = readouts.query(
    "panel == 'NeutIFN15' and universe == 'common_assay_genes' and lineage == 'Neutrophil'"
)
metrics = ["whole_score", "lineage_share_of_score_above_zero", "lineage_share_of_panel_umi"]
readouts = readouts[readouts.tissue.isin(["blood", "tumor"])]
wide = readouts.pivot(index=["cohort", "patient"], columns="tissue", values=metrics)
wide.columns = ["_".join(pair) for pair in wide.columns]
assert not wide.isna().any().any()
rng = np.random.default_rng(20261122)
summary = []
for cohort, sample in wide.groupby(level="cohort"):
    n = len(sample)
    assert n in {11, 5}
    blood, tumor = (sample[f"whole_score_{side}"].to_numpy() for side in ("blood", "tumor"))
    rho = float(spearmanr(blood, tumor).statistic)
    if n <= 6:
        shuffle = np.array(list(permutations(range(n))))
        kind = "Exact"
    else:
        shuffle = np.argsort(rng.random((99_999, n)), axis=1)
        kind = "Monte Carlo with add one"
    permuted = pearsonr(rankdata(blood)[None, :], rankdata(tumor)[shuffle], axis=1).statistic
    exceed = int((np.abs(permuted) >= abs(rho) - 1e-12).sum())
    offset = int(kind.startswith("Monte"))
    indices = rng.integers(0, n, (10_000, n))
    index_blood, index_tumor = blood[indices], tumor[indices]
    varied = (np.ptp(index_blood, axis=1) > 0) & (np.ptp(index_tumor, axis=1) > 0)
    bootstrap = pearsonr(rankdata(index_blood[varied], axis=1), rankdata(index_tumor[varied], axis=1), axis=1)
    lo, hi = np.quantile(bootstrap.statistic, [.025, .975])
    summary.append(dict(
        cohort=cohort, n=n, rho=rho, rho_ci_lo=lo, rho_ci_hi=hi,
        permutation="Exact" if not offset else "Monte Carlo", permutations=len(shuffle),
        permutation_p=(exceed + offset)/(len(shuffle) + offset), patient_bootstraps=int(varied.sum()),
        panel_umi_share_falls=int((sample.lineage_share_of_panel_umi_blood > sample.lineage_share_of_panel_umi_tumor).sum()),
        score_gain_share_falls=int((sample.lineage_share_of_score_above_zero_blood > sample.lineage_share_of_score_above_zero_tumor).sum()),
    ))
table = pd.DataFrame(summary)
table.to_csv(folder / "main_cohort_score_covariation.tsv", sep="\t", index=False)
wide.to_csv(folder / "main_cohort_score_covariation_patients.tsv", sep="\t")
print(table.round(4).to_string(index=False))
