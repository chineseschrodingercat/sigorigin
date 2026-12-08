"""Patient-level orthogonal cell-identity validation with original, fixed CD66b ADT threshold."""
from pathlib import Path
import json
import sys
import joblib
import numpy as np
import pandas as pd
from scipy.io import mmread
from scipy.stats import binomtest, spearmanr
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[1];OUT=HERE/"results"; OUT.mkdir(exist_ok=True)
sys.path.insert(0,str(ROOT/"phase1/spatial"));import fit_reference as rf
IFN=rf.IFN
FOUR=["MX1","ISG15","IFIT3","IFIT2"]
PANELS={"IFN15":IFN,"spatial4":FOUR,"other11":[g for g in IFN if g not in FOUR]}


def mean_score(a,depth):
    if not depth:return np.nan
    return np.log2(1+1e6*np.array(a)/depth).mean(axis=-1)


def summarize_comp(df,selection):
    z=df[selection];depth=int(z.rna_total.sum())
    return int(len(z)),depth,z[IFN].sum().to_numpy(dtype="int64")


def main():
    rng=np.random.default_rng(20261122); assay=[];checks=[];compar=[];genes=[];anchors=[];trans=[]
    model=joblib.load(ROOT/"phase1/spatial/reference_models.pkl.gz")["CRC"]
    fx=(HERE/"sources/reference_features.txt").read_text().splitlines();assert fx==model["features"]
    for raw in sorted((HERE/"compact").glob("*_paired.tsv.gz")):
        sample=raw.name.split("_paired")[0]
        df=pd.read_csv(raw,sep="\t",low_memory=False).reset_index(drop=True)
        assert df.barcode.is_unique and df.barcode.str.startswith(sample+"_").all()
        adt=df.CD66b.ge(1024).to_numpy()
        d=df.rna_total.to_numpy()
        base=(d>=50)&df.n_genes.ge(30).to_numpy()
        sourceN=df.major.eq("Neutrophils").to_numpy()
        sourceM=df.major.isin(["Monocytes","Macrophages"]).to_numpy()
        noiso=df[["IgG1","IgG2a","IgG2b"]].isna().all(axis=1)
        proteins=["CD45","CD3","EpCAM","CD14","CD64"]
        iso=df[["IgG1","IgG2a","IgG2b"]].max(axis=1).to_numpy()
        have_panel=df[["IgG1","IgG2a","IgG2b",*proteins]].notna().all().all()
        def protein_positive(marker):
            val=df[marker].to_numpy()
            return np.isfinite(val)&(val>=10)&(val>=4*(1+iso))
        mp=(protein_positive("CD14")|protein_positive("CD64"))&protein_positive("CD45")
        pure=protein_positive("CD45")&~protein_positive("EpCAM")&~protein_positive("CD3")
        tag=df.annotated.astype(bool).to_numpy()
        npos=int((adt&base).sum())
        total=int(df.loc[base,IFN].sum().sum());n_ifn=int(df.loc[base&adt,IFN].sum().sum())
        checks.append(dict(sample=sample,minimal_cells=int(base.sum()),CD66b_high=npos,
                primary_share_cells=npos/base.sum(),primary_share_IFN=n_ifn/total if total else np.nan,
                high_source_annotated=int((base&adt&tag).sum()),high_source_neut=int((base&adt&sourceN).sum()),
                high_source_M=int((base&adt&sourceM).sum()),high_source_T=int((base&adt&df.major.eq("T_cells")).sum()),
                high_source_tumor=int((base&adt&df.major.eq("Tumor")).sum()),
                source_neuts=int((base&sourceN).sum()),neg_M=int((base&sourceM&~adt).sum()),
                median_high_depth=df.loc[base&adt,"rna_total"].median(),median_M_depth=df.loc[base&sourceM&~adt,"rna_total"].median(),
                median_high_genes=df.loc[base&adt,"n_genes"].median(),median_M_genes=df.loc[base&sourceM&~adt,"n_genes"].median(),
                panel_complete=have_panel,strict_CD66b=int((base&adt&pure).sum()) if have_panel else np.nan,
                low_quality_min10_genes_count=int((~base&adt).sum())))
        for smask,mask in [("primary",base),("RNA100",(d>=100)&df.n_genes.ge(100).to_numpy()),
                            ("author_union",base&tag)]:
            tests=[(smask,mask&adt,mask&~adt&sourceM)]
            if smask=="primary":
                tests.append(("protein_and_author",base&adt&sourceN,base&~adt&sourceM))
                if have_panel:
                    tests.append(("protein_clean",base&adt&pure,base&~adt&sourceM&mp))
            for name,nsel,msel in tests:
                controls={"M":msel}
                if name=="primary":
                    controls.update(T=base&~adt&df.major.eq("T_cells").to_numpy(),
                                    Tumor=base&~adt&df.major.eq("Tumor").to_numpy())
                nN,totalN,vecN=summarize_comp(df,nsel)
                for comp,cs in controls.items():
                    nC,totalC,vecC=summarize_comp(df,cs);matched_depth=min(totalN,totalC)
                    for group,cells,depth,arr in [("N",nN,totalN,vecN),("control",nC,totalC,vecC)]:
                        for j,g in enumerate(IFN):
                            genes.append(dict(sample=sample,rule=name,other=comp,group=group,gene=g,
                                              cells=cells,rna=depth,umi=int(arr[j])))
                    sampled={}
                    if matched_depth>0 and name=="primary":
                        for group,vec,depth in [("N",vecN,totalN),("control",vecC,totalC)]:
                            if depth==matched_depth:
                                simulated=np.repeat(vec[np.newaxis,:],300,axis=0)
                            else:
                                pool=np.append(vec,depth-vec.sum())
                                simulated=rng.multivariate_hypergeometric(pool,matched_depth,size=300,method="marginals")[:,:-1]
                            sampled[group]=simulated
                    for panel,targets in PANELS.items():
                        pos=[IFN.index(g) for g in targets]
                        sn=mean_score(vecN[pos],totalN);sc=mean_score(vecC[pos],totalC)
                        eq=np.nan
                        if sampled:
                            eq=float(np.median(mean_score(sampled["N"][:,pos],matched_depth)-mean_score(sampled["control"][:,pos],matched_depth)))
                        compar.append(dict(sample=sample,rule=name,other=comp,panel=panel,protein_high_cells=nN,
                                           other_cells=nC,neut_total_umi=totalN,control_total_umi=totalC,
                                           neut_score=sn,control_score=sc,delta=sn-sc,matched_depth=matched_depth,depth_equal_delta=eq))
        mc=mmread(HERE/"compact"/(sample+"_identity.mtx")).T.tocsr()
        assert mc.shape==(len(df),len(fx));xx,dep=rf.transform(mc)
        pred,conf=rf.predict(model["models"]["all"],xx,dep>=5)
        for scope,keep in [("annotated_minimal",base&tag),("all_minimal",base)]:
            valid=keep&(conf>=.8);pn=valid&(pred=="N");tp=int((pn&adt).sum())
            anchors.append(dict(sample=sample,scope=scope,cells=int(keep.sum()),protein_positive=int((keep&adt).sum()),
              model_called=int(valid.sum()),model_neut=int(pn.sum()),positive_both=tp,
              protein_positive_fraction_among_modelN=tp/pn.sum() if pn.any() else np.nan,
              modelN_fraction_among_protein_positive=tp/(keep&adt).sum() if (keep&adt).any() else np.nan,
              authorN_and_protein=int((keep&adt&sourceN).sum())))
        pos=base&adt
        for gene in ["FCGR3B","CSF3R","CEACAM8","CLC","SIGLEC8","PRG2","RNASE2","EPX"]:
            trans.append(dict(sample=sample,gene=gene,n_CD66b=int(pos.sum()),positive=int((pos&df[gene].gt(0)).sum()),
                              annotations_missing=int((pos&~tag).sum())))
        print(sample,"CD66b+",npos,"RNA min",int(base.sum()),flush=True)
    tables={"protein_assay_sample_qc":checks,"protein_rna_patient_contrasts":compar,
            "protein_rna_gene_counts":genes,"independent_model_protein_validation":anchors,
            "granulocyte_marker_audit":trans}
    for filename,rows in tables.items():pd.DataFrame(rows).to_csv(OUT/(filename+".tsv"),sep="\t",index=False)
    c=pd.DataFrame(compar);stats=[]
    for (rule,other,panel),g in c.groupby(["rule","other","panel"]):
        for threshold in [10,25,50]:
            good=g[(g.protein_high_cells>=threshold)&(g.other_cells>=threshold)]
            for measure in ["delta","depth_equal_delta"]:
                vals=good[measure].dropna().to_numpy()
                if not len(vals):continue
                ci=np.quantile(np.median(rng.choice(vals,(10000,len(vals)),replace=True),axis=1),[.025,.975])
                nz=vals[vals!=0]
                stats.append(dict(rule=rule,other=other,panel=panel,threshold=threshold,estimate=measure,
                         n=len(vals),positive=int((vals>0).sum()),negative=int((vals<0).sum()),median=np.median(vals),
                         low=ci[0],high=ci[1],min=vals.min(),max=vals.max(),sign_p=binomtest(int((nz>0).sum()),len(nz)).pvalue if len(nz) else np.nan))
    pd.DataFrame(stats).to_csv(OUT/"protein_rna_contrast_summary.tsv",sep="\t",index=False)


if __name__=="__main__":
    with threadpool_limits(limits=3):main()
