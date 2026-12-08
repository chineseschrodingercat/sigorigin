"""Check whether within-cancer patient pairing contributes to the atlas association."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
data = pd.read_csv(HERE.parent/"external_blood_tumor/Wu_patient_IFN15_differences.csv")
group = data.loc[data.protocol.eq("main_CD66b") & data.min_side.ge(20)].reset_index(drop=True)
assert len(group)==17 and group.patient.is_unique and group.score_method.eq("integer_UMI").all()
ranks = rankdata(group[["IFN15_blood","IFN15_tumor"]].to_numpy(),axis=0)
centered = ranks.copy()
indices=[]
for idx in group.groupby("cancer").indices.values():
    centered[idx] -= centered[idx].mean(axis=0)
    if len(idx)>1:
        indices.append(idx)
denominator = np.linalg.norm(centered,axis=0).prod()
observed = (centered[:,0] @ centered[:,1])/denominator
rng = np.random.default_rng(20262121)
draws = 50000
permuted = np.tile(centered[:,1], (draws,1))
for idx in indices:
    order = rng.random((draws,len(idx))).argsort(axis=1)
    permuted[:,idx] = centered[idx[order],1]
sim = (permuted @ centered[:,0])/denominator
p = (1+np.sum(np.abs(sim)>=abs(observed)-1e-12))/(1+draws)
out={"n_total":len(group),"n_in_repeated_cancers":sum(len(i) for i in indices),
     "patient_counts_by_cancer":group.groupby("cancer").size().to_dict(),
     "pooled_spearman":float(np.corrcoef(ranks,rowvar=False)[0,1]),
     "within_cancer_centered_rank_correlation":float(observed),
     "permutations_matched_within_cancer":draws,
     "permutation_p_two_sided_exploratory":float(p)}
(HERE/"wu_within_cancer.json").write_text(json.dumps(out,indent=2),encoding="utf8")
print(json.dumps(out,indent=2))
