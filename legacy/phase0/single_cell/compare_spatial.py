"""Join established per-patient tissue measurements across assays without fitting a model."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT=Path(__file__).resolve().parents[2]
RESULTS=Path(__file__).resolve().parent

def corr(first,second):
    if len(first)<3 or first.nunique()<2 or second.nunique()<2:
        return None
    return float(spearmanr(first,second).statistic)

coverage=pd.read_csv(ROOT/"lanes/metastasis/Marteau_sc_spatial_count_joint.tsv",sep="\t").dropna(subset="sc_patient_id")
assert coverage.spatial_patient_id.is_unique and coverage.sc_patient_id.is_unique
assert coverage.sc_patient_id.str.fullmatch(r"MUI_Innsbruck\.P\d+").all()
coverage["sc_patient_id"]=coverage.sc_patient_id.str.removeprefix("MUI_Innsbruck.")
assay=pd.read_csv(ROOT/"phase0/spatial/results/patient_core_contrasts.tsv",sep="\t")
assay=assay[assay.cohort.eq("CRC")&assay.sensitivity.isin(["primary","epithelial_excluded","author_annotations"])
            &assay.panel.eq("cohort")&assay.other.eq("M")]
assay=assay[["patient","sensitivity","neut_local","other_unique","score_neut","score_other","delta","depth_match_effective_cells","depth_matched_delta"]]
seq=pd.read_csv(RESULTS/"patient_tissue_summary.tsv",sep="\t").query("sample_type=='tumor'")
seq=seq[["patient_id","neut_cells","mmd_cells","neut_spatial4","mmd_spatial4","spatial4_neut_minus_MMD"]]
paired=coverage[["spatial_patient_id","sc_patient_id","tumor_blood_min25"]].merge(
    seq,left_on="sc_patient_id",right_on="patient_id",validate="one_to_one").merge(
    assay,left_on="spatial_patient_id",right_on="patient",how="left",validate="one_to_many")
assert paired.sc_patient_id.nunique()==11 and not paired.duplicated(["sc_patient_id","sensitivity"]).any()
paired.to_csv(RESULTS/"crc_matched_assays.tsv",sep="\t",index=False)
stats={}
for classifier, group in paired.groupby("sensitivity"):
    stats[classifier]={}
    for limit in (10,25,50):
        d=group[group.neut_cells.ge(limit)&group.mmd_cells.ge(limit)&group.neut_local.ge(limit)&group.other_unique.ge(limit)]
        stats[classifier][str(limit)]={"n":len(d),"codes":list(d.sc_patient_id),
            "neut_SP_vs_SC_rho":corr(d.score_neut,d.neut_spatial4),
            "difference_SP_vs_SC_rho":corr(d.delta,d.spatial4_neut_minus_MMD),
            "same_sign_difference":int((np.sign(d.delta)==np.sign(d.spatial4_neut_minus_MMD)).sum())}
(RESULTS/"crc_matched_assays.json").write_text(json.dumps(stats,indent=2),encoding="utf-8")
print(json.dumps(stats,indent=2))
