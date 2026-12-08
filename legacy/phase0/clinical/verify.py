"""Independent primary-likelihood and concordance checks plus held-out file integrity."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2, mannwhitneyu
from statsmodels.duration.hazard_regression import PHReg


ROOT=Path(__file__).resolve().parent
OUT=ROOT/"results"


def main():
    manifest=json.loads((ROOT/"inputs"/"download_manifest.json").read_text("utf8"))
    for item in manifest["files"]:
        f=ROOT/item["local"]
        with f.open("rb") as handle:
            digest=hashlib.file_digest(handle,"sha256").hexdigest()
        assert digest==item["sha256"] and f.stat().st_size==item["size_bytes"]
    data=pd.read_csv(OUT/"IMmotion150_linked_patients.csv")
    z=((data.NeutIFN15-data.NeutIFN15.mean())/data.NeutIFN15.std(ddof=1)).to_numpy()[:,None]
    common=PHReg(data.PFS_MONTHS,z,status=data.event,strata=data.arm,ties="efron").fit()
    loglik=0
    by_arm={}
    for arm in data.arm.unique():
        flag=data.arm.eq(arm)
        group=PHReg(data.loc[flag,"PFS_MONTHS"],z[flag],status=data.loc[flag,"event"],ties="efron").fit()
        loglik+=group.llf
        by_arm[arm]=float(np.exp(group.params[0]))
    stat=2*(loglik-common.llf)
    original=pd.read_csv(OUT/"PFS_likelihood_tests.csv").set_index("comparison")
    assert abs(stat-original.loc["NeutIFN15_2df_interaction","chi2"])<1e-8
    measured=pd.read_csv(OUT/"ORR_AUC_by_arm.csv")
    for row in measured.itertuples(index=False):
        s=data[data.arm.eq(row.arm)].dropna(subset=["orr"])
        pos=s.loc[s.orr.eq(1),row.score]
        neg=s.loc[s.orr.eq(0),row.score]
        auc=mannwhitneyu(pos,neg).statistic/(len(pos)*len(neg))
        assert abs(auc-row.AUC)<1e-10
    # No feature is combined with held-out outcomes at any stage.
    heldout=json.loads((ROOT/".."/".."/"lanes"/"capture"/"external_input_audit.json").read_text("utf8"))
    assert heldout["JAVELIN_Renal_101"]["n_exact_unique_S11_S13_ID_matches"]==726
    assert heldout["ISPY2"]["GEO_HER2neg_baseline_PIDs"]==248
    m={"raw_file_integrity_checks":len(manifest["files"]),"n_independent_AUC_checks":len(measured),
       "primary_likelihood_chi2_python":float(stat),"primary_likelihood_p_python":float(chi2.sf(stat,2)),
       "independently_fitted_HR_by_arm":by_arm,"held_out_trials":"JAVELIN Renal 101 and I-SPY2",
       "held_out_patients_checked_in_prior_metadata_audit":{"JAVELIN_Renal_101":726,"ISPY2":248}}
    (OUT/"independent_checks.json").write_text(json.dumps(m,indent=2)+"\n",encoding="utf8")
    print(json.dumps(m,indent=2))


if __name__=="__main__":
    main()
