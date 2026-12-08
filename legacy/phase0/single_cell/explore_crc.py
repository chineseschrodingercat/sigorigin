"""Run patient-level, exploratory IFN source analysis on the author-released CRC counts."""
import json
from importlib.metadata import version
from pathlib import Path
import sys

import anndata
import h5py
import numpy as np
import pandas as pd
from scipy.stats import binomtest,spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "pilot"))
from lineages import IFN, NEU
from atlas_coverage import as_column

SPATIAL = ["MX1","ISG15","IFIT3","IFIT2"]
IFN_COMPLEMENT = [gene for gene in IFN if gene not in SPATIAL]
MMD = {"Monocyte","Macrophage","Dendritic cell"}
PANELS = {"IFN15":IFN,"spatial4":SPATIAL,"identity":NEU}
GENES = IFN + NEU
VALUE_COLUMNS = ["total_umi", *GENES]
RNG = np.random.default_rng(20261121)


def load_cells():
    file=HERE/"data/MUI_Innsbruck-adata.h5ad"
    with h5py.File(file,"r") as archive:
        labels=archive["obs"]
        keys=["patient_id","sample_id","sample_type","cell_type","treatment_status"]
        obs=pd.DataFrame({key:as_column(labels[key]) for key in keys},index=as_column(labels["_index"]))
        assert obs.index.is_unique and obs["treatment_status"].eq("naive").all()
        symbols=as_column(archive["var/GeneSymbol"])
        columns={g:np.flatnonzero(symbols==g) for g in GENES}
        if any(len(idx)!=1 for idx in columns.values()):
            raise ValueError(f"Missing or ambiguous gene annotation: {columns}")
        serial=np.array([idx[0] for idx in columns.values()])
        matrix=anndata.io.sparse_dataset(archive["layers/counts"])
        if matrix.shape != (len(obs),len(symbols)):
            raise ValueError("The counts layer does not align with the annotations")
        found=np.empty((len(obs),len(GENES)+1),dtype="int64")
        for start in range(0,len(obs),4096):
            block=matrix[start:start+4096]
            if np.any(block.data<0) or not np.all(block.data==np.rint(block.data)):
                raise ValueError("The counts layer does not contain nonnegative integer counts")
            found[start:start+block.shape[0],0]=np.asarray(block.sum(axis=1)).ravel()
            found[start:start+block.shape[0],1:]=block[:,serial].toarray()
    df=obs.join(pd.DataFrame(found,columns=VALUE_COLUMNS,index=obs.index),validate="one_to_one")
    df["lineage"]=df.cell_type.astype("str").replace({label:"MMD" for label in MMD})
    assert df.patient_id.nunique()==12 and df.sample_id.nunique()==36
    if not df.groupby("sample_id",observed=True)[["patient_id","sample_type"]].nunique().eq(1).all().all():
        raise ValueError("A sample has more than one patient or tissue label")
    return df


def score(row, genes):
    return np.log2(1+row[genes]/row["total_umi"]*1e6).mean()


def add_scores(table):
    for label,genes in PANELS.items():
        table[label] = np.log2(1+table[genes].div(table.total_umi,axis=0)*1e6).mean(axis=1)
    return table


def interval_summary(series, *, sign_test=True):
    x=np.asarray(series.dropna(),dtype=float)
    nonzero=x[x!=0]
    if len(x)==0:
        return None
    draws=RNG.choice(x,(10000,len(x)),replace=True)
    return {"n":len(x),"strictly_positive":int(np.sum(x>0)),"strictly_negative":int(np.sum(x<0)),
            "median":float(np.median(x)),"median_patient_bootstrap95":np.quantile(np.median(draws,axis=1),[.025,.975]).tolist(),
            "range":[float(x.min()),float(x.max())],
            "sign_test_p_exploratory":float(binomtest(np.sum(nonzero>0),len(nonzero)).pvalue)
            if sign_test and len(nonzero)>=3 else None}


def basic_compare(cells):
    unit=["patient_id","sample_type","lineage"]
    g=cells.groupby(unit,observed=True)
    lineages=add_scores(g[VALUE_COLUMNS].sum().assign(cells=g.size()))
    totals=add_scores(cells.groupby(unit[:2],observed=True)[VALUE_COLUMNS].sum())
    lineages.to_csv(HERE/"patient_tissue_lineage.tsv",sep="\t")
    n=lineages.xs("Neutrophil",level="lineage")
    mono=lineages.xs("MMD",level="lineage")
    joined=totals.join(n.add_prefix("neut_"),how="left").join(mono.add_prefix("mmd_"),how="left")
    joined["fraction_IFN_UMI_neut"]=joined[["neut_"+g for g in IFN]].sum(axis=1,min_count=1)/joined[IFN].sum(axis=1)
    joined["fraction_total_UMI_neut"]=joined.neut_total_umi/joined.total_umi
    for panel,genes in PANELS.items():
        joined[panel+"_neut_minus_MMD"]=joined["neut_"+panel]-joined["mmd_"+panel]
        joined[panel+"_minus_neut"]=np.log2(1+(
            joined[genes].to_numpy()-joined[["neut_"+g for g in genes]].to_numpy()
        )/(joined.total_umi-joined.neut_total_umi).to_numpy()[:,None]*1e6).mean(axis=1)
        joined[panel+"_drop_N"]=joined[panel]-joined[panel+"_minus_neut"]
        mono_prop=(joined.neut_total_umi/joined.mmd_total_umi).where(joined.mmd_total_umi>=joined.neut_total_umi)
        joined[panel+"_drop_equal_UMI_MMD"]=joined[panel]-np.log2(1+(
            joined[genes].to_numpy()-joined[["mmd_"+g for g in genes]].to_numpy()*mono_prop.to_numpy()[:,None]
        )/(joined.total_umi-joined.neut_total_umi).to_numpy()[:,None]*1e6).mean(axis=1)
    report={}
    blood=joined.xs("blood",level="sample_type")
    tumor=joined.xs("tumor",level="sample_type")
    for cutoff in (10,25,50):
        ok=(joined.neut_cells>=cutoff)&(joined.mmd_cells>=cutoff)
        comparison={}
        for tissue in ["tumor","blood","normal"]:
            selection=joined.loc[ok].xs(tissue,level="sample_type") if tissue in set(joined.loc[ok].index.get_level_values(1)) else joined.iloc[:0]
            comparison[tissue]={key:interval_summary(selection[key],sign_test=not key.startswith("fraction_")) for key in [
                "IFN15_neut_minus_MMD","identity_neut_minus_MMD","spatial4_neut_minus_MMD",
                "fraction_IFN_UMI_neut","fraction_total_UMI_neut","IFN15_drop_N","IFN15_drop_equal_UMI_MMD"]}
            if len(selection)>=3:
                comparison[tissue]["across_patients_rho_whole_vs_removed"]=float(spearmanr(selection.IFN15,selection.IFN15_minus_neut).statistic)
                comparison[tissue]["across_patients_rho_neut_15_vs_4"]=float(spearmanr(selection.neut_IFN15,selection.neut_spatial4).statistic)
                comparison[tissue]["across_patients_rho_whole_15_vs_neut_15"]=float(spearmanr(selection.IFN15,selection.neut_IFN15).statistic)
                other15=selection[["neut_"+g for g in IFN_COMPLEMENT]].div(selection.neut_total_umi,axis=0)*1e6
                comparison[tissue]["across_patients_rho_neut_4_vs_nonoverlap_11"]=float(spearmanr(
                    selection.neut_spatial4,np.log2(1+other15).mean(axis=1)).statistic)
        across=ok.unstack(fill_value=False)
        match=across.index[across.tumor&across.blood]
        comparison["tumor_blood"]={label:interval_summary(tumor.loc[match,label]-blood.loc[match,label]) for label in ["neut_IFN15","mmd_IFN15","neut_spatial4"]}
        comparison["tumor_blood"]["rho_neut_IFN15"]=float(spearmanr(tumor.loc[match].neut_IFN15,blood.loc[match].neut_IFN15).statistic)
        report[str(cutoff)]=comparison
    joined.to_csv(HERE/"patient_tissue_summary.tsv",sep="\t")
    return report


def equal_depth(cells):
    subset=cells[cells.sample_type.eq("tumor") & cells.lineage.isin(["MMD","Neutrophil"])]
    g=subset.groupby(["patient_id","lineage"],observed=True)
    bulk=g[VALUE_COLUMNS].sum().assign(cells=g.size())
    eligible=[]
    for patient in bulk.index.get_level_values(0).unique():
        contact=bulk.xs(patient,level=0)
        if set(contact.index)=={"MMD","Neutrophil"} and contact.cells.min()>=25:
            eligible.append((patient,contact))
    global_min=min(int(contact.total_umi.min()) for _,contact in eligible)
    output=[]
    for patient,contact in eligible:
        for level,depth in [("patient_matched",int(contact.total_umi.min())),("cohort_matched",global_min)]:
            samples={}
            for label, row in contact.iterrows():
                selected=row[IFN].to_numpy(dtype=np.int64)
                remaining=int(row.total_umi)-selected.sum()
                draws=RNG.multivariate_hypergeometric(np.append(selected,remaining),depth,size=300,method="marginals")[:,:-1]
                samples[label]=(np.log2(1+draws/depth*1e6).mean(axis=1),(draws>0).sum(axis=1))
            diff=samples["Neutrophil"][0]-samples["MMD"][0]
            output.append({"patient":patient,"depth_rule":level,"common_umi":depth,
                "median_neut_minus_MMD":np.median(diff),"depth_draw95_lo":np.quantile(diff,.025),
                "depth_draw95_hi":np.quantile(diff,.975),"neut_genes_detected_median":np.median(samples["Neutrophil"][1]),
                "mmd_genes_detected_median":np.median(samples["MMD"][1])})
    out=pd.DataFrame(output)
    out.to_csv(HERE/"tumor_equal_depth.tsv",sep="\t",index=False)
    return {key:interval_summary(group.median_neut_minus_MMD) for key,group in out.groupby("depth_rule")}


def coefficients(train_x,train_y):
    center=train_x.mean(axis=0)
    spread=train_x.std(axis=0)
    spread[spread<=1e-12]=1
    z=(train_x-center)/spread
    intercept=train_y.mean()
    penalty=np.eye(z.shape[1])
    fit=np.linalg.solve(z.T@z+penalty,z.T@(train_y-intercept))
    return center,spread,intercept,fit


def predict_lopo(x,y):
    predicted=np.empty(len(y))
    patients=np.arange(len(y))
    for idx in patients:
        train=patients!=idx
        center,spread,intercept,fit=coefficients(x[train],y[train])
        predicted[idx]=intercept+((x[idx]-center)/spread)@fit
    return predicted


def split_predictions(cells):
    tumor=cells.loc[cells.sample_type.eq("tumor")]
    people=[]
    for patient,sub in tumor.groupby("patient_id",observed=True,sort=True):
        views={str(label):group[VALUE_COLUMNS].to_numpy() for label,group in sub.groupby("lineage",observed=True)}
        if min(len(views.get("Neutrophil",[])),len(views.get("MMD",[])))>=50:
            people.append((str(patient),views))
    records=[]
    for iteration in range(20):
        halves=[]
        for _,views in people:
            summaries=[]
            split={}
            for label,vals in views.items():
                order=RNG.permutation(len(vals))
                split[label]=(vals[order[::2]].sum(axis=0),vals[order[1::2]].sum(axis=0))
            for idx in (0,1):
                raw=pd.DataFrame({label:values[idx] for label,values in split.items()},index=VALUE_COLUMNS).T
                all_cells=raw.sum(axis=0)
                summaries.append([score(all_cells,IFN),score(raw.loc["MMD"],IFN),
                                  raw.loc["Neutrophil","total_umi"]/all_cells.total_umi,
                                  score(raw.loc["Neutrophil"],IFN)])
            halves.append(summaries)
        halves=np.asarray(halves)
        for direction in (0,1):
            x=halves[:,direction,:3]
            y=halves[:,1-direction,3]
            for name,indices in [("train_mean",[]),("whole_IFN15",[0]),("MMD_and_neut_abundance",[1,2]),("base_plus_whole_IFN15",[1,2,0])]:
                pred=predict_lopo(x[:,indices],y)
                records.extend((pid,iteration,direction,name,actual,estimate,abs(actual-estimate))
                               for (pid,_),actual,estimate in zip(people,y,pred))
    out=pd.DataFrame(records,columns=["patient","split","direction","model","measured","estimated","absolute_error"])
    out.to_csv(HERE/"split_patient_predictions.tsv",sep="\t",index=False)
    losses=out.groupby(["patient","model"]).absolute_error.mean().unstack()
    losses.to_csv(HERE/"patient_prediction_errors.tsv",sep="\t")
    return {"patients":len(people),"resplits":20,"equal_patient_MAE":losses.mean().to_dict(),
            "MAE_improvement_added_whole_IFN15":interval_summary(losses.MMD_and_neut_abundance-losses.base_plus_whole_IFN15),
            "MAE_improvement_whole_vs_mean":interval_summary(losses.train_mean-losses.whole_IFN15)}


if __name__=="__main__":
    cells=load_cells()
    result={"n_patients":int(cells.patient_id.nunique()),"n_cells":len(cells),
            "cell_count_by_tissue":cells.groupby("sample_type",observed=True).size().to_dict(),
            "patient_comparisons":basic_compare(cells),"equal_depth":equal_depth(cells),"prediction":split_predictions(cells),
            "software":{"anndata":version("anndata"),"pandas":pd.__version__,"numpy":np.__version__}}
    (HERE/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    for tissue in ("blood","tumor","tumor_blood"):
        print(tissue,result["patient_comparisons"]["25"][tissue],flush=True)
    print(result["prediction"],flush=True)
