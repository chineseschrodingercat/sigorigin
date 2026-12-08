"""Independently recompute logistic interactions, tabulate pCR and evaluate prespecified out-of-fold probabilities."""
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd
import scipy
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import chi2, norm
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from ispy_inputs import HERE, OUT, NAMES

SEED=20261122


def wilson(count,n):
    z=norm.ppf(.975);p=count/n
    center=(p+z*z/(2*n))/(1+z*z/n)
    radius=z/(1+z*z/n)*np.sqrt(p*(1-p)/n+z*z/(4*n*n))
    return center-radius,center+radius


def clinical(d):
    tx=d.treatment.to_numpy();hr=d.hr.to_numpy();mp=d.mp.to_numpy()
    return np.column_stack([tx,hr,mp,tx*hr,tx*mp])


def design(d,z,interactions):
    tx=d.treatment.to_numpy()[:,None]
    cols=[np.ones(len(d)),clinical(d)]
    for sym,interact in interactions:
        s=z[[sym]].to_numpy()
        cols.append(s)
        if interact:cols.append(tx*s)
    return np.column_stack(cols)


def lrt(d,z,smallrule,largerule):
    y=d.pcr.to_numpy(dtype=float)
    def nll(x):
        def f(b):
            eta=x@b
            return np.sum(np.logaddexp(0,eta)-y*eta)
        def gradient(b):
            return x.T@(expit(x@b)-y)
        def hessian(b):
            p=expit(x@b)
            return x.T@((p*(1-p))[:,None]*x)
        opt=minimize(f,np.zeros(x.shape[1]),method="Newton-CG",jac=gradient,hess=hessian,
                     options={"xtol":1e-10,"maxiter":500})
        assert np.max(np.abs(gradient(opt.x)))<5e-5
        return float(opt.fun)
    sm=design(d,z,smallrule);bg=design(d,z,largerule)
    value=2*(nll(sm)-nll(bg))
    return float(value),float(chi2.sf(value,bg.shape[1]-sm.shape[1]))


def out_of_fold(d,description):
    d=d.reset_index(drop=True)
    strat=d.treatment.astype(str)+"_"+d.pcr.astype(str)
    folds=StratifiedKFold(5,shuffle=True,random_state=SEED)
    pred={"ordinary_IFN_and_abundance":np.zeros(len(d)),"add_NeutIFN15":np.zeros(len(d))}
    kfold=np.zeros(len(d),dtype=int)
    for k,(tr,te) in enumerate(folds.split(d,strat),1):
        kfold[te]=k
        scaler=StandardScaler().fit(d.loc[tr,NAMES])
        z=pd.DataFrame(scaler.transform(d[NAMES]),columns=NAMES,index=d.index)
        refs=[(s,True) for s in NAMES[1:]]
        for name,rule in [("ordinary_IFN_and_abundance",refs),("add_NeutIFN15",refs+[(NAMES[0],True)])]:
            # sklearn supplies an unpenalized intercept.
            x=design(d,z,rule)[:,1:]
            score=LogisticRegression(C=1.,solver="lbfgs",max_iter=3000).fit(x[tr],d.pcr.iloc[tr]).predict_proba(x[te])[:,1]
            pred[name][te]=score
    tmp=d[["ID","arm","pcr"]].copy().assign(fold=kfold,**pred)
    tmp.to_csv(OUT/(description+"_fold_predictions.csv"),index=False)
    results=[]
    for name,p in pred.items():
        for group in ["all","control","pembro"]:
            mask=np.ones(len(d),dtype=bool) if group=="all" else d.treatment.eq(int(group=="pembro")).to_numpy()
            y=d.pcr[mask].to_numpy()
            results.append({"subset":description,"model":name,"arm":group,"n":len(y),
                            "AUC":roc_auc_score(y,p[mask]),"Brier":brier_score_loss(y,p[mask])})
    return results


def main():
    raw=pd.read_csv(OUT/"GSE194040_linked_248.csv")
    z=(raw[NAMES]-raw[NAMES].mean())/raw[NAMES].std(ddof=1)
    primary=lrt(raw,z,[("NeutIFN15",False)],[("NeutIFN15",True)])
    valid=raw.IFNg6_measured.eq(6)
    q=raw[valid].copy()
    zz=z[valid].copy()
    refs=[(g,True) for g in NAMES[1:]]
    joint=lrt(q,zz,refs,refs+[("NeutIFN15",True)])
    interaction=lrt(q,zz,refs+[("NeutIFN15",False)],refs+[("NeutIFN15",True)])
    r=pd.read_csv(OUT/"pCR_likelihood_tests.csv")
    for name,t,value in [("one_marker_NeutIFN15","marker_by_treatment",primary),("joint_6_of_6_IFNg","any_increment_2df",joint),("joint_6_of_6_IFNg","conditional_interaction",interaction)]:
        hit=r[r.model.eq(name)&r.test.eq(t)].iloc[0]
        assert abs(hit.lr-value[0])<1e-7 and abs(hit.p-value[1])<1e-7
    rows=[]
    for name,d in [("full",raw),("same_platform",raw[raw.platform.eq("GPL20078")]),("same_batch",raw[raw.batch_adjustment.eq("Linear Adjustment Factor")])]:
        for hr,ds in [("all",d),("negative",d[d.hr.eq(0)]),("positive",d[d.hr.eq(1)])]:
            for arm,dd in ds.groupby("arm"):
                n=len(dd);cc=int(dd.pcr.sum());lo,hi=wilson(cc,n)
                rows.append({"subset":name,"HR":hr,"arm":arm,"n":n,"pCR":cc,"rate":cc/n,"low":lo,"high":hi})
    pd.DataFrame(rows).to_csv(OUT/"pCR_counts_and_CI.csv",index=False)
    metrics=out_of_fold(q,"complete_IFNg6")+out_of_fold(raw,"allow_IFNg5_of6")
    pd.DataFrame(metrics).to_csv(OUT/"out_of_fold_metrics.csv",index=False)
    check={"primary_chi2_and_p":primary,"conditional_any_increment_chi2_and_p":joint,"conditional_interaction_chi2_and_p":interaction,
           "seed_for_fold_split":SEED,"python":platform.python_version(),"numpy":np.__version__,"pandas":pd.__version__,
           "scipy":scipy.__version__,"sklearn":sklearn.__version__}
    if (OUT/"ACRIN_exclusion_result.csv").exists():
        historical = pd.read_csv(OUT/"ACRIN_historical_membership.csv").set_index("ID")
        keep = ~raw.ID.map(historical.confirmed_prerandomization_period)
        removed = lrt(raw[keep], z[keep], [("NeutIFN15",False)], [("NeutIFN15",True)])
        published = pd.read_csv(OUT/"ACRIN_exclusion_result.csv").iloc[0]
        assert abs(removed[0]-published.LR)<1e-7 and abs(removed[1]-published.p)<1e-7
        check["identified_historical_exclusion_chi2_and_p"] = removed
    (OUT/"independent_checks.json").write_text(json.dumps(check,indent=2)+"\n",encoding="utf8")
    print(pd.DataFrame(metrics).query("arm=='all'").round(5).to_string(index=False))
    print(pd.DataFrame(rows).query("subset=='full'").round(4).to_string(index=False))


if __name__=="__main__":main()
