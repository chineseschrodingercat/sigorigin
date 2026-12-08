"""Supplemental source share and profile-density contrasts, with intact per-patient denominators."""
from pathlib import Path
import gzip
import numpy as np
import pandas as pd
from scipy.stats import binomtest
import protein_ifn as core

HERE=core.HERE;OUT=core.OUT
MYELOID={"Monocytes","Macrophages","Dendritic_cells","Mast_cells"}


def rate(n,d):
    return n/d if d else np.nan


def main():
    fractions=[];composition=[];compare=[];protein_control=[];bolli_counts=[];bolli_mmd=[]
    meta=pd.read_csv(next((HERE/"data").glob("*sample_annotation*")),sep="\t").set_index("Sample")
    for file in sorted((HERE/"compact").glob("*_paired.tsv.gz")):
        sample=file.name.split("_paired")[0]
        d=pd.read_csv(file,sep="\t",low_memory=False)
        protein=d.CD66b.ge(1024)
        primary=d.rna_total.ge(50)&d.n_genes.ge(30)
        used=d.annotated.astype(bool)
        source=d.major.fillna("Unknown_author_label").mask(~used,"Absent_from_source_annotations")
        grouped=source.map(lambda k: "Neutrophil" if k=="Neutrophils" else "Other_myeloid" if k in MYELOID
            else "Epithelial_or_tumor" if k in {"NormalEpith","Tumor"} else "Lymphoid" if k in {"T_cells","B_cells"} else
            "Stromal_endothelial" if k in {"Endothelial_cells","Fibroblasts"} else k)
        for group in ["Neutrophil","Other_myeloid","Epithelial_or_tumor","Lymphoid","Stromal_endothelial",
                      "Unknown_author_label","Absent_from_source_annotations"]:
            g=primary&grouped.eq(group)
            composition.append(dict(sample=sample,author_group=group,eligible=int(g.sum()),
                                    CD66b_high=int((g&protein).sum()),CD66b_not_high=int((g&~protein).sum())))
        n=primary&source.eq("Neutrophils");high=primary&protein
        both=int((n&protein).sum())
        compare.append(dict(sample=sample,site=meta.loc[sample,"Anatomic location of scRNA-seq specimen"],
                eligible_raw=int(primary.sum()),eligible_published_annotations=int((used&primary).sum()),CD66b_high=int(high.sum()),
                author_neut=int(n.sum()),both=both,author_neut_CD66b_not_high=int((n&~protein).sum()),
                CD66b_high_other_published=int((high&used&~n).sum()),CD66b_high_not_published=int((high&~used).sum()),
                protein_support_among_published_neut=rate(both,n.sum()),
                published_neut_among_protein_high_all=rate(both,high.sum()),
                published_neut_among_protein_high_annotated=rate(both,(high&used).sum())))
        iso=d[["IgG1","IgG2a","IgG2b"]].max(axis=1)
        positive={k:d[k].ge(10)&d[k].ge(4*(1+iso)) for k in ["CD45","CD3","EpCAM","CD14","CD64"]}
        protein_control.append(dict(sample=sample,base_high=high.sum(),
            high_pass_CD45=(high&positive["CD45"]).sum(),high_CD3_flag=(high&positive["CD3"]).sum(),
            high_EpCAM_flag=(high&positive["EpCAM"]).sum(),high_both_flags=(high&positive["EpCAM"]&positive["CD3"]).sum(),
            median_high_cd66b=d.loc[high,"CD66b"].median(),median_high_isomax=iso[high].median(),
            median_all_isomax=iso[primary].median()))
        universes=[("all_matched_minimal",primary),("published_annotated_minimal",primary&used)]
        figpath=HERE/"compact"/(sample+"_bolli_calls.tsv.gz")
        if figpath.exists():
            calls=pd.read_csv(figpath,sep="\t",low_memory=False)
            assert calls.barcode.is_unique and calls.gene_detection.gt(50).all()
            aligned=calls.set_index("barcode").reindex(d.barcode)
            bb=aligned.bolli_fig1d.eq(True).to_numpy()
            cat=aligned.ctype_max.fillna("Excluded").str.replace("M<U+00F8>","Macrophage",regex=False).str.replace("Mø","Macrophage",regex=False).to_numpy()
            assert np.all(primary[bb]) and int(bb.sum())==int(calls.bolli_fig1d.sum())
            nod=bb&~np.isin(cat,["Debris","*Debris"])&~np.char.startswith(cat.astype(str),"*")
            neu=np.isin(cat,["TAN","bN"])
            macro=np.isin(cat,["Macrophage","Mo"])
            universes.extend([("Bolli_Fig1D",bb),("Bolli_Fig1D_non_debris",nod)])
            for scope,universe in [("Fig1D",bb),("Fig1D_non_debris",nod)]:
                for catn in sorted(set(cat[universe])):
                    cm=universe&(cat==catn)
                    bolli_counts.append(dict(sample=sample,scope=scope,cell_type=catn,cells=cm.sum(),protein_high=(cm&protein).sum()))
                antibody=universe&protein.to_numpy()
                ctl=universe&~protein.to_numpy()&macro
                for subset,nset in [("protein",antibody),("protein_and_Bolli_neut",antibody&neu)]:
                    for panel,pg in core.PANELS.items():
                        nRNA=int(d.loc[nset,"rna_total"].sum());mRNA=int(d.loc[ctl,"rna_total"].sum())
                        A=d.loc[nset,pg].sum().to_numpy();B=d.loc[ctl,pg].sum().to_numpy()
                        ds=core.mean_score(A,nRNA)-core.mean_score(B,mRNA)
                        bolli_mmd.append(dict(sample=sample,scope=scope,neut_rule=subset,panel=panel,n_neut=nset.sum(),
                                              n_M=ctl.sum(),eligible25=nset.sum()>=25 and ctl.sum()>=25,delta=ds))
        for scope,universe in universes:
            high=universe&protein;other=universe&~protein;nh=int(high.sum());no=int(other.sum())
            ruh=int(d.loc[high,"rna_total"].sum());ruo=int(d.loc[other,"rna_total"].sum())
            for panel,genes in core.PANELS.items():
                ah=d.loc[high,genes].sum().to_numpy(dtype="int64");ao=d.loc[other,genes].sum().to_numpy(dtype="int64")
                th=int(ah.sum());to=int(ao.sum())
                f_rna=rate(ruh,ruh+ruo);f_target=rate(th,th+to);rest_density=rate(to,ruo)
                fractions.append(dict(sample=sample,scope=scope,panel=panel,eligible25=(nh>=25 and no>=25),
                   high_cells=nh,other_cells=no,cell_share=rate(nh,nh+no),high_RNA=ruh,other_RNA=ruo,
                   RNA_share=f_rna,high_target=th,other_target=to,target_share=f_target,
                   density_high_vs_all=rate(f_target,f_rna),density_high_vs_rest=rate(rate(th,ruh),rest_density),
                   score_high=core.mean_score(ah,ruh),score_rest=core.mean_score(ao,ruo),
                   delta=core.mean_score(ah,ruh)-core.mean_score(ao,ruo)))
    for name,rows in [("source_fraction_patient",fractions),("protein_author_composition",composition),
                       ("protein_author_overlap",compare),("protein_background",protein_control),
                       ("Bolli_Fig1D_protein_concordance",bolli_counts),("Bolli_Fig1D_M_comparison",bolli_mmd)]:
        pd.DataFrame(rows).to_csv(OUT/(name+".tsv"),sep="\t",index=False)
    rates=pd.DataFrame(fractions)
    summary=[]
    rng=np.random.default_rng(20261122)
    for (scope,panel),g in rates.groupby(["scope","panel"]):
        for countsel,select in [("all",np.ones(len(g),dtype=bool)),("both_ge25",g.eligible25)]:
            ss=g[select]
            if not len(ss):continue
            for name,ref in [("cell_share",0),("RNA_share",0),("target_share",0),
                             ("density_high_vs_all",1),("density_high_vs_rest",1),("delta",0)]:
                v=ss[name].dropna().to_numpy();boot=np.median(rng.choice(v,(10000,len(v)),replace=True),axis=1)
                ci=np.quantile(boot,[.025,.975]);pos=int((v>ref).sum())
                summary.append(dict(scope=scope,panel=panel,eligibility=countsel,measure=name,n=len(v),median=np.median(v),
                   low=ci[0],high=ci[1],minimum=v.min(),maximum=v.max(),above_reference=pos,
                   sign_p=binomtest(pos,len(v)).pvalue if name in {"density_high_vs_all","density_high_vs_rest","delta"} else np.nan))
    pd.DataFrame(summary).to_csv(OUT/"source_fraction_summary.tsv",sep="\t",index=False)
    q=pd.read_csv(OUT/"protein_rna_patient_contrasts.tsv",sep="\t")
    q=q[q.panel.eq("IFN15")&q.other.eq("M")&q.protein_high_cells.ge(25)&q.other_cells.ge(25)]
    primary=q[q.rule.eq("primary")].set_index("sample")
    overlap=[]
    for rule in ["protein_and_author","protein_clean","RNA100","author_union"]:
        grp=q[q.rule.eq(rule)].set_index("sample")
        for sid in grp.index.intersection(primary.index):
            a=primary.loc[sid]; b=grp.loc[sid]
            overlap.append(dict(sample=sid,contrast=rule,primary_delta=a.delta,new_delta=b.delta,
                            diff=b.delta-a.delta,N_score_shift=b.neut_score-a.neut_score,M_score_shift=b.control_score-a.control_score))
    pd.DataFrame(overlap).to_csv(OUT/"fixed_patients_rule_changes.tsv",sep="\t",index=False)


if __name__=="__main__":main()
