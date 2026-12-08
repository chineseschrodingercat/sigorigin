"""Blind across cohorts, infer captured RNA fractions from fixed lineage genes."""
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import re
import sys
import tarfile

import anndata
import h5py
import numpy as np
import pandas as pd
from scipy.optimize import nnls
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.path.insert(0, str(PROJECT/"phase1/paired"))
from compare_panels import human_libraries
from paired_ifn import IFN, NEU, SRC
from atlas_coverage import as_column

SOURCE_SC = PROJECT/"phase0/single_cell/data/MUI_Innsbruck-adata.h5ad"
SOURCE_REFS = PROJECT/"phase0/clinical/inputs"
KEYS = ["cohort","patient","tissue","lineage"]

CRC_LABEL = {
    "Monocyte":"myeloid", "Macrophage":"myeloid", "Dendritic cell":"myeloid",
    "T cell CD4":"T_NK", "T cell CD8":"T_NK", "Treg":"T_NK", "gamma-delta":"T_NK", "NK cell":"T_NK",
    "B cell":"B", "GC B cell":"B", "Plasma IgA":"B", "Plasma IgG":"B",
    "Cancer cell":"epithelial", "Epithelial cell":"epithelial", "Tuft":"epithelial",
    "Endothelial cell":"stroma", "Fibroblast":"stroma", "Pericyte":"stroma", "Schwann cell":"stroma",
}
LUNG_LABEL = {
    "bNeutrophils":"Neutrophil","tNeutrophils":"Neutrophil",
    "bMonocytes":"myeloid","bpDC":"myeloid","tMoMacDC":"myeloid","tpDC":"myeloid",
    "bT cells":"T_NK","tT cells":"T_NK","bNK cells":"T_NK","tNK cells":"T_NK",
    "bB cells":"B","tB cells":"B","bPlasma cells":"B","tPlasma cells":"B",
    "Ciliated cells":"epithelial","Club cells":"epithelial","Type I cells":"epithelial","Type II cells":"epithelial",
    "Endothelial cells":"stroma","Fibroblasts":"stroma","Smooth muscle cells":"stroma",
}


def chosen_markers(overlap):
    mcp=pd.read_csv(SOURCE_REFS/"MCPcounter_genes.txt",sep="\t")["HUGO symbols"].dropna()
    hallmarks=(SOURCE_REFS/"h.all.v2025.1.Hs.symbols.gmt").read_text(encoding="utf-8").splitlines()
    forbidden=set(IFN)
    for row in hallmarks:
        if row.startswith(("HALLMARK_INTERFERON_ALPHA_RESPONSE\t","HALLMARK_INTERFERON_GAMMA_RESPONSE\t")):
            forbidden.update(row.split("\t")[2:])
    extra={"EPCAM","KRT8","KRT18","KRT19"}
    markers=sorted(((set(mcp)|set(NEU)|extra)-forbidden)&overlap)
    core=sorted(set(NEU)&set(markers))
    assert len(core)>=2 and set(IFN)<=overlap and not set(markers)&set(IFN)
    (HERE/"marker_manifest.json").write_text(json.dumps({"core_markers":core,"all_markers":markers,
          "omitted_for_inflammatory_overlap":sorted((set(mcp)|set(NEU)|extra)&forbidden)},indent=2),encoding="utf8")
    return markers,core


def crc(obs, h5, genes, members, tissues=("blood", "tumor")):
    keys={"patient_id":"patient","sample_type":"tissue","cell_type":"author_lineage"}
    labels=pd.DataFrame({label:as_column(obs[field]) for field,label in keys.items()})
    allowed=labels.patient.isin(members)&labels.tissue.isin(tissues)
    actual=labels.loc[allowed].copy()
    ref=as_column(h5["var/GeneSymbol"])
    columns=np.array([np.flatnonzero(ref==g).item() for g in genes])
    sparse=anndata.io.sparse_dataset(h5["layers/counts"])
    batches=[]
    for start in range(0,len(labels),4096):
        indices=np.flatnonzero(allowed.iloc[start:start+4096])
        if not len(indices):
            continue
        block=sparse[start:start+4096][indices]
        counts=np.c_[np.asarray(block.sum(axis=1)).ravel(),block[:,columns].toarray()]
        batches.append(pd.DataFrame(counts.astype(np.int64),columns=["total_umi",*genes],index=indices+start))
    actual=actual.join(pd.concat(batches),validate="one_to_one")
    actual["lineage"]=actual.author_lineage.map({**CRC_LABEL,"Neutrophil":"Neutrophil"}).fillna("other")
    return actual.assign(cohort="CRC")


def lung_library(args, genes):
    member,annotation=args
    with tarfile.open(SRC/"GSE127465_RAW.tar") as arc:
        contents=arc.extractfile(member).read()
    expr=pd.read_csv(io.BytesIO(contents),compression="gzip",sep="\t",usecols=["barcode",*genes])
    merged=annotation.merge(expr,left_on="Barcode",right_on="barcode",how="left",validate="one_to_one")
    if merged[genes].isna().any().any():
        raise ValueError("Author-retained barcode absent from "+member)
    return merged


def lung(meta, members, genes, people):
    selected=meta.loc[meta.patient.isin(people)].rename(columns={"original_lineage":"author_lineage"})
    tasks=[]
    for library,d in selected.groupby("Library"):
        member,=[m for m in members if re.search(f"_human_{library}_raw",m)]
        tasks.append((member,d))
    with ThreadPoolExecutor(max_workers=5) as pool:
        blocks=list(pool.map(lambda args:lung_library(args,genes),tasks))
    out=pd.concat(blocks,ignore_index=True)
    out["lineage"]=out.author_lineage.map(LUNG_LABEL)
    personal=out.author_lineage.fillna("").str.fullmatch(r"Patient\d+-specific")
    out.loc[personal,"lineage"]="epithelial"
    out["lineage"]=out.lineage.fillna("other")
    return out.assign(cohort="NSCLC")


def with_background(frame):
    frame["panel_umi"]=frame[IFN].sum(axis=1)
    frame["background"]=frame.total_umi-frame.panel_umi
    assert frame.background.ge(0).all()
    return frame


def aggregate(frame):
    return frame.groupby(KEYS,sort=True,observed=True).sum(numeric_only=True)


def measured(frame):
    total=frame.groupby(level=[0,1,2]).sum()
    neut=frame.xs("Neutrophil",level="lineage")
    remaining=total-neut
    f=pd.DataFrame({"background_share":neut.background/total.background,
                    "panel_share":neut.panel_umi/total.panel_umi,
                    "density_ratio":(neut.panel_umi/neut.background)/(remaining.panel_umi/remaining.background)})
    assert f.notna().all().all()
    return f


def split_background_truth(block):
    quantities=block.groupby("lineage").sum(numeric_only=True)
    combined=quantities.sum()
    return quantities.loc["Neutrophil","background"]/combined.background


def reference(frame, markers, core):
    avg_profiles=frame[markers].div(frame.background,axis=0).groupby(level="lineage").mean()*1e6
    other=frame.loc[frame.index.get_level_values("lineage")!="Neutrophil"].groupby(level=[0,1,2]).sum()
    core_background=float((other[core].sum(axis=1)/other.background*1e6).mean())
    core_neut=avg_profiles.loc["Neutrophil",core].sum()
    centers=measured(frame)
    total=frame.groupby(level=[0,1,2]).sum()
    marker_scale=np.sqrt(np.maximum((total[markers].div(total.background,axis=0)*1e6).mean(),1.0))
    design=avg_profiles.div(marker_scale,axis=1).T.to_numpy()
    penalty=10*np.linalg.norm(design,axis=0).max()
    return {"center":centers.median(),"core_neut":core_neut,"core_other":core_background,
            "design":np.vstack((design,np.full(design.shape[1],penalty))),
            "penalty":penalty,"order":list(avg_profiles.index),"scale":marker_scale}


def predict(profile, refs, markers, core):
    cp=profile[markers]/profile.background*1e6
    alpha_core=float(np.clip((cp[core].sum()-refs["core_other"])/(refs["core_neut"]-refs["core_other"]),0,1))
    solution,_=nnls(refs["design"],np.r_[cp/refs["scale"],refs["penalty"]])
    alpha_nnls=float(solution[refs["order"].index("Neutrophil")]/solution.sum())
    return {"median_reference":refs["center"].background_share,"core_3":alpha_core,"multilineage":alpha_nnls}


def source_from_share(a,density_ratio):
    return density_ratio*a/(1-a+density_ratio*a)


def run(frame, markers, core):
    combined=aggregate(frame)
    refs={(cohort,tissue):reference(values,markers,core)
          for (cohort,tissue),values in combined.groupby(level=["cohort","tissue"])}
    capture={c:list(d.index.get_level_values("patient").unique()) for c,d in combined.groupby(level="cohort")}
    result=[]
    rng=np.random.default_rng(20261122)
    for (cohort,patient,tissue),cells in frame.groupby(KEYS[:3],sort=True):
        outer=next(c for c in capture if c!=cohort)
        ref=refs[outer,tissue]
        for number in range(10):
            which=np.zeros(len(cells),dtype=bool)
            for _,idx in cells.groupby("lineage",observed=True).indices.items():
                which[rng.permutation(idx)[::2]]=True
            for parity,indices in enumerate((which,~which)):
                mixed=cells.iloc[indices]
                totals=mixed[["background",*markers]].sum()
                truth=cells.iloc[~indices]
                n=truth.loc[truth.lineage.eq("Neutrophil")]
                target_share=float(n.panel_umi.sum()/truth.panel_umi.sum())
                intrinsic_share=float(n.background.sum()/truth.background.sum())
                predicted=predict(totals,ref,markers,core)
                predicted["provided_sample_composition"]=split_background_truth(mixed)
                for kind,estimate in predicted.items():
                    value=(float(ref["center"].panel_share) if kind=="median_reference" else
                           source_from_share(estimate,float(ref["center"].density_ratio)))
                    result.append((cohort,outer,patient,tissue,number,parity,kind,intrinsic_share,estimate,target_share,value))
    output=pd.DataFrame(result,columns=["cohort","training","patient","tissue","split","orientation","method",
                                        "true_background_share","estimated_background_share","true_panel_share","estimated_panel_share"])
    assert (output.cohort!=output.training).all()
    for variable in ("background_share","panel_share"):
        output[variable+"_AE"]=(output["true_"+variable]-output["estimated_"+variable]).abs()
    output.to_csv(HERE/"patient_split_predictions.tsv",sep="\t",index=False)
    number=["background_share_AE","panel_share_AE","true_panel_share","estimated_panel_share",
            "true_background_share","estimated_background_share"]
    patients=output.groupby(["cohort","tissue","patient","method"])[number].mean().reset_index()
    patients.to_csv(HERE/"patient_errors.tsv",sep="\t",index=False)
    summary=[]
    for (cohort,tissue,method),rows in patients.groupby(["cohort","tissue","method"]):
        loss=rows.panel_share_AE.to_numpy()
        loo=(loss.sum()-loss)/(len(loss)-1)
        summary.append({"cohort":cohort,"tissue":tissue,"method":method,"n":len(rows),
              "MAE_neut_background":float(rows.background_share_AE.mean()),
              "MAE_neut_panel":float(rows.panel_share_AE.mean()),"MAE_leave_one_range":[float(loo.min()),float(loo.max())],
              "rho_panel":float(spearmanr(rows.true_panel_share,rows.estimated_panel_share).statistic)
                           if rows.estimated_panel_share.round(10).nunique()>1 else None})
    (HERE/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False),encoding="utf-8")
    print(pd.DataFrame(summary).round(4).to_string(index=False))


if __name__=="__main__":
    paired=pd.read_csv(PROJECT/"phase1/paired/comparator_panel_sources.tsv",sep="\t")
    eligibility=paired[["cohort","patient"]].drop_duplicates().groupby("cohort").patient.agg(list).to_dict()
    assert {c:len(x) for c,x in eligibility.items()}=={"CRC":11,"NSCLC":5}
    meta,members,lung_genes=human_libraries()
    with h5py.File(SOURCE_SC,"r") as f:
        markers,core=chosen_markers(set(as_column(f["var/GeneSymbol"]))&lung_genes)
        columns=[*markers,*IFN]
        crc_cells=crc(f["obs"],f,columns,eligibility["CRC"])
    lung_cells=lung(meta,members,columns,eligibility["NSCLC"])
    keep=[*KEYS,"total_umi",*columns]
    frame=with_background(pd.concat([crc_cells[keep],lung_cells[keep]],ignore_index=True))
    run(frame.drop(columns="total_umi"),markers,core)
