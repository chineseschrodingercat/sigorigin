"""Summarize exploratory correlations in exactly the same patients across tissues."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.stats import rankdata,spearmanr

ROOT=Path(__file__).resolve().parent
summary=pd.read_csv(ROOT/"patient_tissue_summary.tsv",sep="\t")
tumor=summary.loc[summary.sample_type.eq("tumor")].set_index("patient_id")
blood=summary.loc[summary.sample_type.eq("blood")].set_index("patient_id").reindex(tumor.index)
ids=tumor.index[(tumor.neut_cells>=25)&(tumor.mmd_cells>=25)&(blood.neut_cells>=25)&(blood.mmd_cells>=25)]
scores=pd.DataFrame({"tumor_neut":tumor.loc[ids].neut_IFN15,"blood_neut":blood.loc[ids].neut_IFN15,
              "tumor_whole":tumor.loc[ids].IFN15,"blood_whole":blood.loc[ids].IFN15})

rng=np.random.default_rng(20261122)
resampled=scores.to_numpy()[rng.integers(len(ids),size=(20000,len(ids)))]
ranks=rankdata(resampled,axis=1)
centered=ranks-ranks.mean(axis=1,keepdims=True)
norm=np.linalg.norm(centered,axis=1)

output={"patients":list(ids),"median_captured_IFN_fraction":{
       "blood":float(blood.loc[ids].fraction_IFN_UMI_neut.median()),
       "tumor":float(tumor.loc[ids].fraction_IFN_UMI_neut.median())}}
contrasts={"blood_neut_vs_tumor_neut":(0,1),"tumor_whole_vs_tumor_neut":(0,2),"blood_whole_vs_tumor_neut":(0,3)}
for name,(i,j) in contrasts.items():
    denominator=norm[:,i]*norm[:,j]
    valid=denominator>0
    rho=np.clip((centered[valid,:,i]*centered[valid,:,j]).sum(axis=1)/denominator[valid],-1,1)
    output[name]={"rho":float(spearmanr(scores.iloc[:,i],scores.iloc[:,j]).statistic),
                  "patient_bootstrap95":np.quantile(rho,[.025,.975]).tolist()}
scores.to_csv(ROOT/"crc_compartment_scores.tsv",sep="\t")
(ROOT/"crc_compartment_correlations.json").write_text(json.dumps(output,indent=2),encoding="utf-8")
print(json.dumps(output,indent=2))
