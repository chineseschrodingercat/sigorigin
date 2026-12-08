"""Check exact attribution against direct full-array rankings over all group orders."""
from hashlib import sha256
from itertools import permutations
import json
from math import factorial
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from score_attribution import attribute, META, source_panels

HERE = Path(__file__).resolve().parent
profiles = np.load(HERE / "lineage_profiles.npz")
keys = pd.DataFrame(profiles["keys"], columns=META)
genes = profiles["genes"].tolist()
target = [genes.index(name) for name in source_panels()["NeutIFN15"]]
subjects = keys.groupby(META[:3]).indices
checks = []
for cohort in ("CRC", "NSCLC"):
    patient = min(person for study, person, tissue in subjects if study == cohort and tissue == "blood")
    for tissue in ("blood", "tumor"):
        matrix = profiles["counts"][subjects[(cohort, patient, tissue)]]
        vector = matrix.sum(axis=0)
        cohort_values = matrix[:, target]
        group_count = len(cohort_values)
        direct = {}
        for subset in range(2**group_count):
            x = vector.copy()
            entries = [r for r in range(group_count) if subset & (1 << r)]
            x[target] = cohort_values[entries].sum(axis=0)
            direct[subset] = rankdata(x)[target].mean() / len(x)
        total = np.zeros(group_count)
        for order in permutations(range(group_count)):
            visited = 0
            for k in order:
                next_subset = visited | (1 << k)
                total[k] += direct[next_subset] - direct[visited]
                visited = next_subset
        total /= factorial(group_count)
        baseline, observed, calculated, _ = attribute(matrix, target)
        error = float(max(np.max(np.abs(total - calculated)), abs(baseline-direct[0]),
                          abs(observed-direct[2**group_count-1])))
        assert error < 1e-12
        checks.append({"cohort":cohort, "patient":patient, "tissue":tissue, "orders":factorial(group_count),
                       "max_absolute_error":error})

result = pd.read_csv(HERE / "patient_lineage_score_decomposition.tsv", sep="\t")
closure = result.groupby([*META[:3], "panel", "universe"]).agg(parts=("lineage_additive_score", "sum"),
                    baseline=("zero_panel_score", "first"), full=("whole_score", "first"))
assert len(closure) == 43*3*2
max_closure_error = (closure.parts - (closure.full - closure.baseline)).abs().max()
assert max_closure_error < 1e-12
urls = {"GSE111907_processed_data.txt.gz": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE111nnn/GSE111907/suppl/GSE111907_processed_data.txt.gz",
        "GSE111907_samples.soft": "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE111907&targ=gsm&form=text&view=quick",
        "GSE111907_series.soft": "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE111907&targ=self&form=text&view=quick"}
files = {name: {"source": url, "bytes": (HERE/name).stat().st_size, "sha256": sha256((HERE/name).read_bytes()).hexdigest()}
         for name, url in urls.items()}
report = {"independent_patient_order_calculation": checks, "lineage_sum_verified_n_samples_by_panel_and_universe": len(closure),
          "maximum_sum_minus_observed_score_gain": float(max_closure_error), "downloaded_inputs": files}
(HERE / "verification.json").write_text(json.dumps(report, indent=2), encoding="utf8")
print(json.dumps(report, indent=2))
