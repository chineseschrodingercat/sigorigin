"""Compare fixed IFN panels and all-cell versus common-immune denominators."""
from concurrent.futures import ThreadPoolExecutor
import gzip
import io
import json
import re
import tarfile

import anndata
import h5py
import numpy as np
import pandas as pd

from paired_ifn import HERE, ROOT, SRC, IFN, summarize, rho
from atlas_coverage import as_column

ALPHA_GMT=ROOT/"phase0/clinical/inputs/h.all.v2025.1.Hs.symbols.gmt"
GAMMA=["IDO1","CXCL10","CXCL9","HLA-DRA","STAT1","IFNG"]
LABELS={"Neutrophil","Other myeloid","T lineage","B lineage","NK cell","Mast cell",
        "Eosinophil","Baso","bBasophils","tMast cells"}


def source_panels():
    contents=ALPHA_GMT.read_text(encoding="utf-8").splitlines()
    alpha=[row.split("\t")[2:] for row in contents if row.startswith("HALLMARK_INTERFERON_ALPHA_RESPONSE\t")]
    assert len(alpha)==1 and len(alpha[0])==97
    return {"NeutIFN15":IFN,"IFNalpha_without_15":[g for g in alpha[0] if g not in IFN],"IFNgamma6":GAMMA}


def human_libraries():
    meta=pd.read_csv(SRC/"GSE127465_human_cell_metadata_54773x25.tsv.gz",sep="\t").rename(
       columns={"Patient":"patient","Tissue":"tissue","Major cell type":"original_lineage",
                "Total counts":"total_umi"})
    with tarfile.open(SRC/"GSE127465_RAW.tar") as arc:
        members=[n for n in arc.getnames() if re.search(r"_human_p\db\d_raw_counts.tsv.gz$|_human_p\dt\d_raw_counts.tsv.gz$",n)]
        with gzip.GzipFile(fileobj=arc.extractfile(members[0])) as cell_data:
            genes=cell_data.readline().decode().strip().split("\t")[1:]
    return meta,members,set(genes)


def count_lung(m, all_genes):
    filename, annotation=m
    with tarfile.open(SRC/"GSE127465_RAW.tar") as arc:
        contents=arc.extractfile(filename).read()
    expr=pd.read_csv(io.BytesIO(contents),compression="gzip",sep="\t",usecols=["barcode",*all_genes])
    merged=annotation.merge(expr,left_on="Barcode",right_on="barcode",validate="one_to_one",how="left")
    if merged[all_genes].isna().any().any():
        raise ValueError(f"Some author-retained cells in {filename} have no matching barcode")
    g=merged.groupby(["patient","tissue","original_lineage"],observed=True,dropna=False)
    return g[["total_umi",*all_genes]].sum().assign(cells=g.size())


def read_cells():
    panels=source_panels()
    annotation,members,lung_genes=human_libraries()
    archive=ROOT/"phase0/single_cell/data/MUI_Innsbruck-adata.h5ad"
    with h5py.File(archive,"r") as h:
        crc_genes=as_column(h["var/GeneSymbol"])
        overlap=lung_genes & set(crc_genes)
        available={name:[g for g in genes if g in overlap] for name,genes in panels.items()}
        wanted=list(dict.fromkeys(g for genes in available.values() for g in genes))
        cols=np.array([np.flatnonzero(crc_genes==g).item() for g in wanted])
        meta=h["obs"]
        keys={"patient_id":"patient","sample_type":"tissue","cell_type":"original_lineage"}
        obs=pd.DataFrame({label:as_column(meta[field]) for field,label in keys.items()})
        obs["original_lineage"]=obs.original_lineage.astype(str).replace(
            {"Monocyte":"MMD","Macrophage":"MMD","Dendritic cell":"MMD"})
        X=anndata.io.sparse_dataset(h["layers/counts"])
        matrix=np.empty((len(obs),len(wanted)+1),dtype=np.int64)
        for i in range(0,len(obs),4096):
            block=X[i:i+4096]
            matrix[i:i+block.shape[0],0]=np.asarray(block.sum(axis=1)).ravel()
            matrix[i:i+block.shape[0],1:]=block[:,cols].toarray()
    combined=obs.join(pd.DataFrame(matrix,columns=["total_umi",*wanted]))
    g=combined.groupby(list(keys.values()),observed=True,dropna=False)
    crc=g[["total_umi",*wanted]].sum().assign(cells=g.size()).reset_index().assign(cohort="CRC")
    by_lib=dict(tuple(annotation.groupby("Library")))
    assignments=[(member,by_lib[re.search(r"_human_(p\d[bt]\d)_raw",member).group(1)]) for member in members]
    with ThreadPoolExecutor(max_workers=5) as pool:
        partial=list(pool.map(lambda segments:count_lung(segments,wanted),assignments))
    lung=pd.concat(partial).groupby(level=[0,1,2],dropna=False).sum().reset_index().assign(cohort="NSCLC")
    source=pd.concat([crc,lung],ignore_index=True)
    for cohort,size in {"CRC":126991,"NSCLC":54773}.items():
        assert source.loc[source.cohort.eq(cohort),"cells"].sum()==size
    label_map=pd.read_csv(HERE/"lineage_counts.tsv",sep="\t")[["cohort","original_lineage","lineage"]].drop_duplicates()
    source=source.merge(label_map,on=["cohort","original_lineage"],how="left",validate="many_to_one")
    assert not source.lineage.isna().any()
    return source,panels,available


def source_fraction(source,available,people):
    records=[]
    for (cohort,patient,tissue),group in source.groupby(["cohort","patient","tissue"]):
        if (cohort,patient) not in people.index or tissue not in ("blood","tumor"):
            continue
        for label, cells in [("all",group),("shared_immune",group.loc[group.lineage.isin(LABELS)])]:
            neut=cells.loc[cells.lineage.eq("Neutrophil")]
            cell_umi=cells.total_umi.sum(); neut_umi=neut.total_umi.sum()
            for panel,genes in available.items():
                all_gene=cells[genes].sum().sum()
                neut_gene=neut[genes].sum().sum()
                ratio=(neut_gene/neut_umi)/((all_gene-neut_gene)/(cell_umi-neut_umi)) if neut_gene and all_gene>neut_gene else np.nan
                records.append(dict(cohort=cohort,patient=patient,tissue=tissue,denominator=label,panel=panel,
                                    neut_fraction=neut_gene/all_gene if all_gene else np.nan, relative_density=ratio,
                                    total_panel_umi=all_gene,neut_panel_umi=neut_gene,neut_all_RNA_fraction=neut_umi/cell_umi))
    return pd.DataFrame(records)


def main():
    source,full,available=read_cells()
    paired=pd.read_csv(HERE/"paired_patients.tsv",sep="\t").set_index(["cohort","patient"])
    eligible=paired[paired[["blood_neut_cells","blood_mmd_cells","tumor_neut_cells","tumor_mmd_cells"]].min(axis=1,skipna=False)>=25]
    f=source_fraction(source,available,eligible)
    f.to_csv(HERE/"comparator_panel_sources.tsv",sep="\t",index=False)
    results={}
    for (cohort,denom,panel),d in f.groupby(["cohort","denominator","panel"]):
        x=d.pivot(index="patient",columns="tissue",values=["neut_fraction","relative_density"])
        share=x.neut_fraction
        density=x.relative_density
        results["/".join((cohort,denom,panel))]={"n":len(x),"blood_share":float(share.blood.median()),
             "tumor_share":float(share.tumor.median()),"paired_share_difference":summarize(share.blood-share.tumor),
             "tumor_relative_density":float(density.tumor.median()) if density.tumor.notna().any() else None}
    lineage=pd.read_csv(HERE/"lineage_share.tsv",sep="\t")
    incidence=lineage.query("panel=='IFN15' and tissue=='tumor'").merge(
        eligible.reset_index()[["cohort","patient"]],on=["cohort","patient"],validate="many_to_one")
    fractions=incidence.pivot(index=["cohort","patient"],columns="lineage",values="panel_umi_share").fillna(0).groupby(level=0).median()
    fractions.to_csv(HERE/"tumor_lineage_median_fractions.tsv",sep="\t")
    leave_one={}
    for cohort,x in eligible.groupby(level=0):
        for label,cols in [("blood_vs_tumor_N",["blood_IFN15_neut_score","tumor_IFN15_neut_score"]),
                          ("tumor_whole_vs_N",["tumor_IFN15_whole_score","tumor_IFN15_neut_score"])]:
            out={}
            for subject in x.index:
                z=x.drop(index=subject)[cols]
                out[subject[1]]=rho(z.iloc[:,0],z.iloc[:,1])
            leave_one[f"{cohort}/{label}"]=out
    doc={"comparator_published_n":{k:len(v) for k,v in full.items()},"comparison_genes":available,
         "comparison_genes_missing":{k:sorted(set(v)-set(available[k])) for k,v in full.items()},
         "sources":results,"leave_one_patient_correlations":leave_one}
    (HERE/"comparator_panel_summary.json").write_text(json.dumps(doc,indent=2,allow_nan=False),encoding="utf-8")


if __name__=="__main__":
    main()
