"""Check an alternate publicly released Van Allen baseline matrix and study-specific benefit labels."""
from pathlib import Path
import pandas as pd
import numpy as np
import gseapy
from sklearn.metrics import roc_auc_score
from score_cohorts import RAW,OUT,SETS,tab

def main():
    x=tab("Van_Zhang_logexpr.tsv.gz",index_col=0)
    d=tab("Van_SKCM_pre_aPD1_keys.tsv").set_index("ID")
    assert len(d)==36 and set(x.columns)==set(d.index)
    score_input=x.dropna().loc[lambda m:m.max(axis=1)>m.min(axis=1)]
    assert set(sum(SETS.values(),[])).issubset(score_input.index)
    gs=gseapy.gsva(data=score_input,gene_sets=SETS,kcdf="Gaussian",weight=1,mx_diff=True,
                    abs_rnk=False,min_size=1,max_size=500,threads=2,outdir=None)
    s=gs.res2d.pivot(index="Name",columns="Term",values="ES").astype(float)
    out=s.join(d[["response"]],validate="one_to_one")
    out.rename_axis("patient").to_csv(OUT/"Van_Allen_study_endpoint_sensitivity.tsv",sep="\t")
    print("Zhang 36 sample baseline release, 14/22 binary benefit endpoint:",roc_auc_score(out.response,out.Neut_IFN15))

if __name__=="__main__":
    main()
