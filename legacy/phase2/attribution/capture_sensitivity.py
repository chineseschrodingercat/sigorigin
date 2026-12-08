"""Quantify how much selectively unobserved tumor-neutrophil RNA tips the paired result."""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1] / "phase1/paired/comparator_panel_sources.tsv"
rows = pd.read_csv(SOURCE, sep="\t")
index = ["cohort", "denominator", "panel", "patient"]
neut = rows.pivot(index=index, columns="tissue", values="neut_panel_umi")
total = rows.pivot(index=index, columns="tissue", values="total_panel_umi")
other = total - neut
assert (neut > 0).all().all() and (other > 0).all().all()
odds = neut / other
people = pd.DataFrame({
    "blood_observed": neut.blood / total.blood,
    "tumor_observed": neut.tumor / total.tumor,
    "tumor_multiplier_for_blood_share": odds.blood / odds.tumor,
    "tumor_multiplier_for_half_share": 1 / odds.tumor,
})
results = []
for (cohort, denominator, panel), group in people.groupby(level=index[:3]):
    for factor in [1, 2, 5, 10, 20]:
        corrected = factor * group.tumor_observed / (1 + (factor - 1) * group.tumor_observed)
        gap = group.blood_observed - corrected
        results.append({
            "cohort": cohort, "denominator": denominator, "panel": panel, "tumor_multiplier": factor,
            "patients": len(group), "n_blood_share_still_higher": int(gap.gt(0).sum()),
            "median_blood_minus_corrected_tumor_percentage_points": 100 * gap.median(),
            "minimum_multiplier_for_a_patient_tie": group.tumor_multiplier_for_blood_share.min(),
            "median_multiplier_for_patient_tie": group.tumor_multiplier_for_blood_share.median(),
            "max_multiplier_for_a_patient_tie": group.tumor_multiplier_for_blood_share.max(),
            "median_multiplier_for_tumor_majority": group.tumor_multiplier_for_half_share.median(),
        })
people.to_csv(HERE / "capture_sensitivity_patients.tsv", sep="\t")
results = pd.DataFrame(results)
results.to_csv(HERE / "capture_sensitivity_summary.tsv", sep="\t", index=False)
print(results.query("denominator == 'all' and panel == 'NeutIFN15'").round(3).to_string(index=False))
