"""Exploratory cross-cohort prediction of panel attribution using measured RNA fractions."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit

ROOT=Path(__file__).resolve().parent

def main():
    file=ROOT/"comparator_panel_sources.tsv"
    source=pd.read_csv(file,sep="\t")
    target=source.query("panel=='NeutIFN15' and denominator=='all'").copy()
    umi=pd.read_csv(ROOT/"sample_sources.tsv",sep="\t",usecols=["cohort","patient","tissue","all_umi","neut_umi"])
    target=target.merge(umi,on=["cohort","patient","tissue"],validate="one_to_one")
    neut_background=target.neut_umi-target.neut_panel_umi
    other_background=target.all_umi-target.total_panel_umi-neut_background
    target["neut_background_fraction"]=neut_background/(neut_background+other_background)
    target["relative_density"]= (target.neut_panel_umi/neut_background)/(
        (target.total_panel_umi-target.neut_panel_umi)/other_background)
    assert not target.duplicated(["patient","cohort","tissue"]).any()
    assert target.neut_background_fraction.between(0,1,inclusive="neither").all()
    outputs=[]
    summary={}
    for training_cohort in sorted(target.cohort.unique()):
        training=target.loc[target.cohort.eq(training_cohort)]
        testing=target.loc[target.cohort.ne(training_cohort)].copy()
        assert testing.cohort.nunique()==1
        settings=training.groupby("tissue").agg(
             median_share=("neut_fraction","median"),median_density=("relative_density","median"))
        testing=testing.merge(settings,on="tissue",validate="many_to_one")
        testing["equal_transcript_density"]=testing.neut_background_fraction
        testing["outside_cohort_tissue_median"]=testing.median_share
        testing["outside_cohort_density_calibration"]=expit(
            logit(testing.neut_background_fraction)+np.log(testing.median_density))
        testing["training_cohort"]=training_cohort
        outputs.append(testing)
        names=["equal_transcript_density","outside_cohort_tissue_median","outside_cohort_density_calibration"]
        for tissue, cases in testing.groupby("tissue"):
            loss=cases[names].sub(cases.neut_fraction,axis=0).abs().mean()
            name="/".join([training_cohort,str(cases.cohort.iloc[0]),tissue])
            summary[name]={"n":len(cases),"outside_cohort_density_calibration":float(cases.median_density.iloc[0]),
                           "MAE":loss.to_dict()}
    tab=pd.concat(outputs,ignore_index=True)
    tab.to_csv(ROOT/"transport_source_predictions.tsv",sep="\t",index=False)
    (ROOT/"transport_source_summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False),encoding="utf-8")
    print(json.dumps(summary,indent=2))

if __name__=="__main__":
    main()
