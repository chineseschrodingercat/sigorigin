"""Fixed-horizon RMST sensitivity and independent checks of inference and score ranks."""
import json
from pathlib import Path
import platform
import zipfile

from lxml import etree
import numpy as np
import pandas as pd
import scipy
from scipy.stats import chi2, norm
import statsmodels
from statsmodels.duration.hazard_regression import PHReg
from statsmodels.regression.linear_model import OLS

from javelin_inputs import BOOK, MARKERS

OUT=Path(__file__).resolve().parent/"results"
ARMS=["sunitinib","avelumab_axitinib"]


def rmst_pseudovalues(group,tau=12):
    t=group.PFS_MONTHS.to_numpy(dtype=float)
    e=group.event.to_numpy(dtype=bool)
    moments=np.unique(t[e & (t < tau)])
    at=t[:,None]>=moments
    d=e[:,None] & (t[:,None]==moments)
    nr=at.sum(axis=0)
    ne=d.sum(axis=0)
    widths=np.diff(np.r_[0.,moments,tau])
    base=float(widths@np.r_[1.,np.cumprod(1-ne/nr)])
    yr=nr-at.astype(int)
    n_event=ne-d.astype(int)
    residual=np.divide(n_event,yr,out=np.zeros_like(yr,dtype=float),where=(yr>0))
    loo=widths[0]+np.cumprod(1-residual,axis=1)@widths[1:]
    return base,len(t)*base-(len(t)-1)*loo


def check_ranks():
    # Independent lookup via XML elements for both ends of the patient matrix.
    source_rows=[]
    with zipfile.ZipFile(BOOK) as z:
        strings=["".join(el.itertext()) for el in etree.fromstring(z.read("xl/sharedStrings.xml"))]
        with z.open("xl/worksheets/sheet13.xml") as sh:
            for event,row in etree.iterparse(sh,events=["end"],tag="{*}row"):
                if row.get("r")=="2":
                    ids=[strings[int(row[i].findtext("{*}v"))] for i in (1,-1)]
                elif int(row.get("r"))>2:
                    c=row[0]
                    symbol=strings[int(c.findtext("{*}v"))] if c.get("t")=="s" else "__row_"+row.get("r")
                    source_rows.append([symbol,float(row[1].findtext("{*}v")),float(row[-1].findtext("{*}v"))])
                row.clear()
                while row.getprevious() is not None:
                    del row.getparent()[0]
    source=pd.DataFrame(source_rows,columns=["symbol",*ids]).groupby("symbol").mean()
    measured=pd.read_csv(OUT/"scores_before_outcome_join.csv").set_index("ID")
    genes=pd.read_csv(OUT/"gene_coverage.csv")
    diffs=[]
    for sid in ids:
        a=source[sid].to_numpy()
        for name in MARKERS:
            symbols=genes.loc[genes.signature.eq(name),"observed_symbol"].dropna().to_list()
            vals=source.loc[symbols,sid]
            ranks=[((a<x).sum()+.5*((a==x).sum()+1))/len(a) for x in vals]
            diffs.append(abs(np.mean(ranks)-measured.loc[sid,name]))
    assert max(diffs)<1e-11
    return float(max(diffs))


def main():
    df=pd.read_csv(OUT/"JAVELIN_linked_patients.csv")
    # Identical globally defined baseline SD to the R fits (ddof=1).
    z=(df.NeutIFN15-df.NeutIFN15.mean())/df.NeutIFN15.std(ddof=1)
    grouped={}
    loglik=0.
    pseudo=np.zeros(len(df))
    rmst={}
    rcheck=pd.read_csv(OUT/"arm_followup.csv").set_index("arm")
    for arm in ARMS:
        mask=df.arm.eq(arm)
        part=df[mask]
        ff=PHReg(part.PFS_MONTHS,z[mask].to_numpy()[:,None],status=part.event,ties="efron").fit()
        loglik+=ff.llf
        grouped[arm]=float(np.exp(ff.params[0]))
        rmst[arm],pseudo[mask]=rmst_pseudovalues(part)
        assert abs(rmst[arm]-rcheck.loc[arm,"RMST_12_months"])<1e-8
    shared=PHReg(df.PFS_MONTHS,z.to_numpy()[:,None],status=df.event,strata=df.arm,ties="efron").fit()
    lr=2*(loglik-shared.llf)
    res=pd.read_csv(OUT/"PFS_tests.csv").set_index("comparison")
    assert abs(lr-res.loc["interaction_NeutIFN15","lr"])<1e-8
    over=df.arm.eq("avelumab_axitinib").astype(float)
    terms=pd.DataFrame({"const":1.0,"combo":over,"score_z":z,"score_z_combo":z*over})
    model=OLS(pseudo,terms).fit(cov_type="HC3")
    coefficients=model.params.to_numpy()
    covariance=model.cov_params().to_numpy()
    rows=[]
    for name,vec in {"sunitinib":[0,0,1,0],"avelumab_axitinib":[0,0,1,1],"combination_minus_sunitinib":[0,0,0,1]}.items():
        v=np.asarray(vec)
        slope=float(v@coefficients)
        se=float(np.sqrt(v@covariance@v))
        rows.append({"population":name,"RMST_months_per_SD":slope,"low":slope-norm.ppf(.975)*se,
                     "high":slope+norm.ppf(.975)*se,"p":2*norm.sf(abs(slope/se))})
    pd.DataFrame(rows).to_csv(OUT/"RMST12_effects.csv",index=False)
    ctl=pd.read_csv(OUT/"published_26_gene_control.csv").set_index("arm")
    comparative={a:{"calculated":float(ctl.loc[a,"hr"]),"published":expected} for a,expected in
        [("Avelumab+Axitinib",.60),("Sunitinib",.89)]}
    assert all(abs(row["calculated"]-row["published"])<.025 for row in comparative.values())
    maxdiff=check_ranks()
    obj={"primary_python_chi2":float(lr),"primary_python_p":float(chi2.sf(lr,1)),"separate_python_within_arm_HR":grouped,
         "RMST_KM_area_R_Python_match":{"months":12,"KM_RMST_by_arm":rmst},
         "published_positive_control_source":"https://doi.org/10.1038/s41591-020-1044-8 (Fig. 2a; pooled median of S16 score)",
         "published_positive_control":comparative,"independent_universe_rank_max_absolute_deviation_8_scores":maxdiff,
         "packages":{"python":platform.python_version(),"pandas":pd.__version__,"numpy":np.__version__,"scipy":scipy.__version__,"statsmodels":statsmodels.__version__}}
    (OUT/"independent_checks.json").write_text(json.dumps(obj,indent=2)+"\n",encoding="utf8")
    print(json.dumps(obj,indent=2))
    print(pd.DataFrame(rows).to_string(index=False))


if __name__=="__main__":
    main()
