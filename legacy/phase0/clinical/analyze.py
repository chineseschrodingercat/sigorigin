"""Prespecified IMmotion150 patient-level exploratory scores, ORR, and validation inputs."""
import json
import math
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy.stats import rankdata, norm
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler


ROOT=Path(__file__).resolve().parent
SRC=ROOT/"inputs"/"IMmotion150"
OUT=ROOT/"results"
SEED=20261121
IFN15="IFIT1 MX1 HERC5 IFI6 ISG15 IFIT3 RSAD2 GBP1 IFIT2 XAF1 PARP9 UBE2L6 IRF7 PARP14 APOL6".split()
IFNG6="IDO1 CXCL10 CXCL9 HLA-DRA STAT1 IFNG".split()
NAMES=["NeutIFN15","IFNalpha","IFNg6","NeuAbundance"]
ARMS=["sunitinib","atezo","atezo_bev"]


def write_json(name,obj):
    (OUT/name).write_text(json.dumps(obj,indent=2,ensure_ascii=False)+"\n",encoding="utf8")


def make_scores():
    path=SRC/"data_mrna_seq_tpm.txt"
    matrix=pd.read_csv(path,sep="\t",index_col=0,keep_default_na=False,na_values=["", "NA"])
    n_original=len(matrix)
    missing_index=int(matrix.index.isna().sum())
    n_duplicate=int(matrix.index.duplicated().sum())
    matrix=matrix.loc[matrix.index.notna()].groupby(level=0,sort=False).mean()
    assert matrix.columns.is_unique
    hallmark=[line.split("\t")[2:] for line in (ROOT/"inputs"/"h.all.v2025.1.Hs.symbols.gmt").read_text().splitlines() if line.startswith("HALLMARK_INTERFERON_ALPHA_RESPONSE\t")]
    assert len(hallmark)==1
    mcp=pd.read_csv(ROOT/"inputs"/"MCPcounter_genes.txt",sep="\t")
    abundance=mcp.loc[mcp["Cell population"].eq("Neutrophils"),"HUGO symbols"].tolist()
    alpha_full=hallmark[0]
    overlap=sorted(set(alpha_full)&set(IFN15))
    sets=dict(zip(NAMES,[IFN15,[g for g in alpha_full if g not in IFN15],IFNG6,abundance],strict=True))
    all_genes=sorted({g for gs in sets.values() for g in gs if g in matrix.index})
    indices=matrix.index.get_indexer(all_genes)
    rankcols={}
    minimum=None
    maximum=None
    for sid in matrix:
        column=matrix[sid].to_numpy(dtype=float)
        finite=np.isfinite(column)
        ranks=np.full(len(column),np.nan)
        ranks[finite]=rankdata(column[finite],method="average")/finite.sum()
        rankcols[sid]=ranks[indices]
        ng=int(finite.sum())
        minimum=ng if minimum is None else min(minimum,ng)
        maximum=ng if maximum is None else max(maximum,ng)
    ranks=pd.DataFrame(rankcols,index=all_genes)
    scores=pd.DataFrame(index=matrix.columns)
    gene_rows=[]
    coverage={}
    for name,genes in sets.items():
        available=[g for g in genes if g in ranks.index]
        values=ranks.loc[available]
        scores[name]=values.mean(axis=0).where(values.count(axis=0)>=math.ceil(.8*len(genes)))
        coverage[name]={"defined":len(genes),"present":len(available),"missing":sorted(set(genes)-set(available)),
                        "min_finite_per_patient":int(values.count(axis=0).min()),"n_valid_patients":int(scores[name].count())}
        for g in genes:
            gene_rows.append({"signature":name,"gene":g,"in_matrix":g in available,
                              "n_finite":int(ranks.loc[g].count()) if g in available else 0})
    scores.index.name="SAMPLE_ID"
    scores.to_csv(OUT/"scores_before_outcome_join.csv",float_format="%.12g")
    pd.DataFrame(gene_rows).to_csv(OUT/"signature_gene_coverage.csv",index=False)
    write_json("score_qc.json",{"profiles":len(scores),"original_gene_rows":n_original,"unique_symbols":len(matrix),
               "missing_symbol":missing_index,"duplicated_symbols_collapsed":n_duplicate,"min_finite_genes":minimum,
               "max_finite_genes":maximum,"alpha_source_size":len(alpha_full),"IFN15_removed_from_alpha":overlap,"coverage":coverage})
    return scores


def make_patient_table(scores):
    options=dict(sep="\t",comment="#",dtype=str,keep_default_na=False,na_values=["","NA"])
    ps=pd.read_csv(SRC/"data_clinical_patient.txt",**options)
    samples=pd.read_csv(SRC/"data_clinical_sample.txt",**options)
    assert samples.PATIENT_ID.is_unique and samples.SAMPLE_ID.is_unique and ps.PATIENT_ID.is_unique
    assert set(samples.SAMPLE_ID)==set(scores.index) and set(samples.PATIENT_ID)==set(ps.PATIENT_ID)
    df=samples.merge(ps,on="PATIENT_ID",validate="one_to_one").merge(scores,on="SAMPLE_ID",validate="one_to_one")
    assert df.SAMPLE_TREATMENT.eq("Pre").all()
    lookup={("Atezolizumab",""):"atezo",("Atezolizumab","Bevacizumab"):"atezo_bev",("None","Sunitinib"):"sunitinib"}
    df["arm"]=[lookup[(ici,other)] for ici,other in zip(df.ICI_RX,df.NON_ICI_RX.fillna(""))]
    df["PFS_MONTHS"]=pd.to_numeric(df.PFS_MONTHS)
    df["event"]=df.PFS_STATUS.map({"1:Progressed":1,"0:Not_Progressed":0})
    assert df.event.notna().all() and df.PFS_MONTHS.ge(0).all()
    df["orr"]=df.RESPONSE.map({"Complete Response":1,"Partial Response":1,"Stable Disease":0,"Progressive Disease":0})
    assert df.orr.isna().equals(df.RESPONSE.isna())
    df=df[["PATIENT_ID","SAMPLE_ID","arm","CLINICAL_STAGE","PFS_MONTHS","event","RESPONSE","orr",*NAMES]]
    assert df[NAMES].notna().all().all()
    df.to_csv(OUT/"IMmotion150_linked_patients.csv",index=False,float_format="%.12g")
    return df


def wilson(k,n):
    z=norm.ppf(.975)
    p=k/n
    center=(p+z*z/(2*n))/(1+z*z/n)
    half=(z/(1+z*z/n))*np.sqrt(p*(1-p)/n+z*z/(4*n*n))
    return center-half,center+half


def orr_by_arm(df):
    rows=[]
    counts=[]
    deltas=[]
    for j,arm in enumerate(ARMS):
        arm_data=df[df.arm.eq(arm)]
        sub=arm_data.dropna(subset=["orr"]).copy()
        y=sub.orr.eq(1)
        n,k=len(sub),int(y.sum())
        lo,hi=wilson(k,n)
        counts.append({"arm":arm,"n_all":len(arm_data),"n_PFS":arm_data.PFS_MONTHS.count(),"PFS_events":int(arm_data.event.sum()),
                       "n_ORR":n,"n_missing_ORR":len(arm_data)-n,"CR":int(arm_data.RESPONSE.eq("Complete Response").sum()),
                       "PR":int(arm_data.RESPONSE.eq("Partial Response").sum()),"SD":int(arm_data.RESPONSE.eq("Stable Disease").sum()),
                       "PD":int(arm_data.RESPONSE.eq("Progressive Disease").sum()),"ORR":k/n,"ORR_low":lo,"ORR_high":hi})
        rng=np.random.default_rng(SEED+j)
        wa=rng.multinomial(k,np.full(k,1/k),size=5000)
        wb=rng.multinomial(n-k,np.full(n-k,1/(n-k)),size=5000)
        draws={}
        values={}
        for name in NAMES:
            pos=sub.loc[y,name].values[:,None]
            neg=sub.loc[~y,name].values[None,:]
            h=np.greater(pos,neg).astype(float)+.5*np.equal(pos,neg)
            draws[name]=np.einsum("ij,ij->i",wa@h,wb)/(k*(n-k))
            auc=h.mean()
            assert np.isclose(auc,roc_auc_score(y,sub[name]))
            values[name]=auc
            lower,upper=np.quantile(draws[name],[.025,.975])
            rows.append({"arm":arm,"score":name,"n":n,"responders":k,"AUC":auc,"AUC_low":lower,"AUC_high":upper})
        for ref in NAMES[1:]:
            lower,upper=np.quantile(draws["NeutIFN15"]-draws[ref],[.025,.975])
            deltas.append({"arm":arm,"reference":ref,"AUC_15_minus_reference":values["NeutIFN15"]-values[ref],"low":lower,"high":upper})
    pd.DataFrame(counts).to_csv(OUT/"trial_counts_and_ORR.csv",index=False)
    pd.DataFrame(rows).to_csv(OUT/"ORR_AUC_by_arm.csv",index=False)
    pd.DataFrame(deltas).to_csv(OUT/"ORR_paired_AUC_differences.csv",index=False)


def cross_validated_orr(df):
    d=df.dropna(subset=["orr"]).reset_index(drop=True)
    y=d.orr.astype(int).to_numpy()
    group=d.arm+"_"+d.orr.astype(str)
    arms=np.column_stack([d.arm.eq(arm).to_numpy() for arm in ["atezo","atezo_bev"]]).astype(float)
    preds={name:np.empty(len(d)) for name in ["reference","plus_NeutIFN15"]}
    folds=np.zeros(len(d),dtype=int)
    for fold,(train,test) in enumerate(StratifiedKFold(5,shuffle=True,random_state=SEED).split(d,group),1):
        folds[test]=fold
        scaler=StandardScaler().fit(d.iloc[train][NAMES])
        z=scaler.transform(d[NAMES])
        baseline=np.column_stack([arms,z[:,1:]])
        matrices={"reference":baseline,"plus_NeutIFN15":np.column_stack([baseline,z[:,0],arms*z[:,0,None]])}
        for name,matrix in matrices.items():
            fit=LogisticRegression(C=1.0,solver="lbfgs",max_iter=3000).fit(matrix[train],y[train])
            preds[name][test]=fit.predict_proba(matrix[test])[:,1]
    op=d[["PATIENT_ID","arm","orr"]].copy().assign(fold=folds,**preds)
    op.to_csv(OUT/"ORR_out_of_fold_predictions.csv",index=False,float_format="%.12g")
    result=[]
    for name in preds:
        for arm in ["overall",*ARMS]:
            mask=np.ones(len(d),dtype=bool) if arm=="overall" else d.arm.eq(arm).to_numpy()
            result.append({"model":name,"population":arm,"n":int(mask.sum()),
                           "Brier":brier_score_loss(y[mask],preds[name][mask]),"AUC":roc_auc_score(y[mask],preds[name][mask])})
    pd.DataFrame(result).to_csv(OUT/"ORR_out_of_fold_metrics.csv",index=False)


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    sc=make_scores()
    df=make_patient_table(sc)
    sc.corr(method="spearman").to_csv(OUT/"signature_spearman.csv")
    correlations=sc.corr(method="pearson")
    write_json("descriptive_qc.json",{"known_stage_levels":df.CLINICAL_STAGE.value_counts().to_dict(),
                "PFS_month_range":df.PFS_MONTHS.agg(["min","max"]).to_dict(),"PFS_zero":int(df.PFS_MONTHS.eq(0).sum()),
                "score_VIF":dict(zip(NAMES,np.diag(np.linalg.inv(correlations.to_numpy())))),
                "python":platform.python_version(),"numpy":np.__version__,"pandas":pd.__version__,"scipy":scipy.__version__,"sklearn":sklearn.__version__})
    sc.describe().to_csv(OUT/"score_distribution.csv")
    orr_by_arm(df)
    cross_validated_orr(df)
    print((OUT/"trial_counts_and_ORR.csv").read_text())
    print((OUT/"ORR_out_of_fold_metrics.csv").read_text())


if __name__=="__main__":
    main()
