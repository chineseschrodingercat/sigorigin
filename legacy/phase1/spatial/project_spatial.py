"""Map IFN-blinded labels, verify reserved anchors and test prespecified geometry."""
from pathlib import Path
import gzip
import io
import sys
import h5py
import joblib
import numpy as np
import pandas as pd
from scipy.io import mmread
from scipy.sparse import csc_matrix
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits

import fit_reference as ref
sys.path.insert(0,str(ref.ROOT/"phase0/spatial"))
import analyze_spatial as first
OUT=ref.OUT
SRC=ref.ROOT/"phase0/spatial/raw"
CHECK=["FCGR3B","CSF3R","ELANE","MPO"]


def raw(path):
    folder=path.parent if path.suffix==".h5" else path.parent.parent
    meta=next(p for p in folder.iterdir() if p.name.endswith(("cells.parquet","cells.parquet.gz")))
    if meta.suffix==".gz":
        with gzip.open(meta,"rb") as f:obs=pd.read_parquet(io.BytesIO(f.read()))
    else:
        obs=pd.read_parquet(meta)
    if path.suffix==".h5":
        with h5py.File(path) as h:
            g=h["matrix"];ids=g["barcodes"].asstr()[()]; names=g["features/name"].asstr()[()]
            mask=g["features/feature_type"].asstr()[()]=="Gene Expression"
            mat=csc_matrix((g["data"][()],g["indices"][()],g["indptr"][()]),tuple(g["shape"][()])).T
    else:
        ids=pd.read_csv(folder/"cell_feature_matrix/barcodes.tsv.gz",header=None)[0].to_numpy()
        f=pd.read_csv(folder/"cell_feature_matrix/features.tsv.gz",header=None,sep="\t")
        mask=f[2].eq("Gene Expression").to_numpy();names=f[1].to_numpy()
        mat=mmread(path).T.tocsr()
    obs=obs.set_index("cell_id",verify_integrity=True).loc[ids].copy()
    obs["raw_row"]=np.arange(len(obs))
    gs={v:i for i,v in enumerate(names) if mask[i]}
    return mat,obs,gs


def oldrule(mat,gs,positions,cohort):
    features=[g for g in first.ALL_MARKERS if g in gs]
    a=mat[positions][:,[gs[g] for g in features]].toarray()
    d=pd.DataFrame(a,columns=features).reindex(columns=first.ALL_MARKERS,fill_value=0)
    return first.gate(d,cohort)[0],d


def summarize(local,meta,cohort):
    info=meta
    d=local
    a=d["merged"].to_numpy()
    valid=(d["depth"].to_numpy()>=5)&np.isfinite(d[["x_centroid","y_centroid"]].to_numpy()).all(axis=1)
    x=d[["x_centroid","y_centroid"]].to_numpy()
    dept=d.depth.to_numpy()
    tar=d[first.PANEL[cohort]].to_numpy(float)
    out=[]
    for rule in (["model","author_consensus"] if cohort=="CRC" else ["model","heldout_anchor_N"]):
        lab=d.pred.to_numpy().copy()
        lab[d.high.to_numpy()==False]="-"
        if rule=="author_consensus":
            lab[(lab=="N")&(d.author.to_numpy()!="Neutrophil")]="-"
            lab[(lab=="M")&(d.author.to_numpy()!="Macrophage")]="-"
            lab[(lab=="T")&(d.author.to_numpy()!="T cell")]="-"
        if rule=="heldout_anchor_N":
            lab[(lab=="N")&~d.heldout_anchor.to_numpy()]="-"
        for comp in ["M","T"]:
            ns=np.flatnonzero(valid&(lab=="N"));cs=np.flatnonzero(valid&(lab==comp))
            nn,cc,distance=first.local_pairs(x,ns,cs)
            nscore=first.score(tar[nn].sum(axis=0),dept[nn].sum())
            cscore=first.score(tar[cc].sum(axis=0),dept[cc].sum())
            out.append(dict(**info,rule=rule,other=comp,n_N=len(ns),n_other=len(cs),n_N_local=len(nn),
                            n_neighbor_unique=len(cc),eligible=len(nn)>=25 and len(cc)>=25,
                            neut_score=nscore,other_score=cscore,delta=nscore-cscore))
    return out


def check_geometry(d,info):
    xy=d[["x_centroid","y_centroid"]].to_numpy();finite=np.isfinite(xy).all(axis=1)
    valid=d.depth.ge(5).to_numpy()&finite
    n=valid&d.high.to_numpy()&d.pred.eq("N").to_numpy()&d.author.eq("Neutrophil").to_numpy()
    epi=valid&d.high.to_numpy()&d.pred.eq("E").to_numpy()&d.author.eq("Cancer cell").to_numpy()
    cancer=np.flatnonzero(epi); n_neut=n.sum()
    near_dist=cKDTree(xy[n]).query(xy[cancer])[0] if n_neut else np.full(len(cancer),np.nan)
    positions=np.flatnonzero(valid)
    local_n=cKDTree(xy[positions]).query_ball_point(xy[cancer],r=50,return_length=True)-1 if len(cancer) else np.empty(0)
    c=d.iloc[cancer].copy()
    c["local_density"]=local_n
    c["near_dist"]=near_dist
    c["distance_bin"]=np.select([near_dist<=15,near_dist>=30],["near","far"],default="mid")
    c["oldN"]=c.old.eq("N")
    clean=(c.nucleus_count.eq(1)&c.cell_area.gt(0)&c.nucleus_area.gt(0)&c.cell_area.le(4*c.nucleus_area)
           &c.segmentation_method.fillna("").astype(str).str.contains("boundary|interior",case=False,regex=True))
    rows=[]; standardized=[]
    for label,ds in [("all",c),("clean",c[clean])]:
        for group in ["near","far","mid"]:
            z=ds[ds.distance_bin.eq(group)]
            rows.append(dict(**info,geometry=label,proximity=group,consensus_neuts=int(n_neut),cancer_cells=len(z),
                             old_neut_gate=int(z.oldN.sum()),rate=float(z.oldN.mean()) if len(z) else np.nan,
                             area_median=z.cell_area.median(),depth_median=z.depth.median(),density_median=z.local_density.median()))
        if ds.empty:
            continue
        z=ds[["oldN","distance_bin","identity_marker_depth","depth","local_density"]].copy()
        z["depth_bin"]=pd.qcut(z.depth-z.identity_marker_depth,4,labels=False,duplicates="drop")
        z["density_bin"]=pd.qcut(z.local_density,4,labels=False,duplicates="drop")
        z=z[z.distance_bin.isin(["near","far"])]
        strata=z.groupby(["depth_bin","density_bin","distance_bin"],observed=True).oldN.agg(["sum","size"]).unstack()
        if not ({"near","far"}<=set(strata.columns.get_level_values(1))):
            continue
        strata=strata.dropna()
        w=np.minimum(strata["size","near"],strata["size","far"])
        if w.sum()==0: continue
        rates={region:float(np.average(strata["sum",region]/strata["size",region],weights=w))for region in ["near","far"]}
        standardized.append(dict(**info,geometry=label,consensus_neuts=int(n_neut),
                                 effective_each=int(w.sum()),common_strata=len(w),
                                 near_rate=rates["near"],far_rate=rates["far"],difference=rates["near"]-rates["far"]))
    return rows,standardized


def main():
    artifacts=joblib.load(ref.HERE/"reference_models.pkl.gz")
    author=first.crc_annotations()
    cross=first.CROSS.set_index("spatial_patient_id").patient_id.to_dict()
    reg=first.RUNS.sort_values(["patient","tissue","run"]).drop_duplicates(["patient","tissue"])
    earliest=set(reg.loc[reg.tissue.eq("c"),"sample_id"])
    confusion=[]; spatial=[]; area=[]; standardized=[]; lung_controls=[]; samplelist=[]; ids=[]
    for cohort,fitname in [("CRC","CRC"),("NSCLC","COMMON")]:
        fm=artifacts[fitname]; features=fm["features"]
        paths=sorted(list((SRC/cohort).rglob("*cell_feature_matrix.h5"))+list((SRC/cohort).rglob("matrix.mtx.gz")))
        for path in paths:
            region=path.parent.name if path.suffix==".h5" else path.parent.parent.name
            if cohort=="CRC" and not set(first.RUNS.loc[first.RUNS.region.eq(region),"sample_id"])&earliest:
                continue
            mat,obs,gs=raw(path)
            if set(features)-set(gs):
                raise ValueError("Feature mismatch across public spatial panels")
            for sam,person,tissue,run,part in first.tissue_splits(path,obs,cohort):
                if cohort=="CRC" and sam not in earliest:continue
                take=part.raw_row.to_numpy()
                temp=part[["x_centroid","y_centroid","cell_area","nucleus_area","nucleus_count","segmentation_method",
                           "transcript_counts"]].rename(columns={"transcript_counts":"depth"}).copy()
                train=cross.get(person,"all") if cohort=="CRC" else "all"
                if pd.isna(train):train="all"
                xx,dep=ref.transform(mat[take][:,[gs[g] for g in features]])
                pred,pp=ref.predict(fm["models"][train],xx,dep>=5)
                temp["pred"]=pred;temp["high"]=pp>=.8;temp["identity_depth"]=dep
                temp["merged"]=np.where(pp>=.8,pred,"-")
                # Access the held-out identity probes and the outcome only after obtaining fixed predictions.
                labels,pdata=oldrule(mat,gs,take,cohort)
                temp["old"]=labels
                temp["identity_marker_depth"]=pdata[["CEACAM8","CXCR1","CXCR2"]].sum(axis=1).to_numpy()
                temp["author"]=author.reindex(temp.index).astype("string").fillna("Unlinked").to_numpy() if cohort=="CRC" else "Unlinked"
                for gene in first.PANEL[cohort]:
                    temp[gene]=pdata[gene].to_numpy()
                ca=pdata[CHECK].to_numpy()>0
                temp["heldout_anchor"]=(ca.sum(axis=1)>=2)&(ca[:,:2].sum(axis=1)>=1)
                info=dict(cohort=cohort,patient=person,sample=sam,held_out_reference_patient=train)
                count=temp[temp.depth>=5].groupby(["merged","old","author"],observed=True,dropna=False).size().rename("cells").reset_index()
                for k,v in info.items():count[k]=v
                confusion.append(count)
                spatial.extend(summarize(temp,info,cohort))
                if cohort=="CRC":
                    observed,adjusted=check_geometry(temp,info)
                    area.extend(observed);standardized.extend(adjusted)
                else:
                    for lab,mask in [("ref_N",temp.merged.eq("N")),("ref_other",~temp.merged.isin(["N","-"])),
                                     ("abstain",temp.merged.eq("-"))]:
                        cm=temp.depth.ge(5)&mask;z=temp[cm]; ix=cm.to_numpy()
                        lung_controls.append(dict(**info,call=lab,cells=len(z),anchor_positive=int(z.heldout_anchor.sum()),
                            anchor_rate=z.heldout_anchor.mean(),**{g:int(ca[ix,j].sum()) for j,g in enumerate(CHECK)}))
                samplelist.append(dict(**info,all_cells=len(temp),retained_identity5=int((dep>=5).sum()),
                    high_confidence=int(temp.high.sum()),refN=int(temp.merged.eq("N").sum()),refM=int(temp.merged.eq("M").sum())))
                ids.append(pd.DataFrame(dict(cohort=cohort,patient=person,sample=sam,
                    cell_id=temp.index.to_numpy(),highest_class=pred,model_score=pp,identity_depth=dep.astype("int32"))))
                print(cohort,person,"N",int(temp.merged.eq("N").sum()),"M",int(temp.merged.eq("M").sum()),flush=True)
    pd.concat(confusion,ignore_index=True).to_csv(OUT/"spatial_lineage_crosstabs.tsv",sep="\t",index=False)
    pd.DataFrame(spatial).to_csv(OUT/"spatial_local_contrasts.tsv",sep="\t",index=False)
    pd.DataFrame(area).to_csv(OUT/"spatial_proximity.tsv",sep="\t",index=False)
    pd.DataFrame(standardized).to_csv(OUT/"spatial_proximity_adjusted.tsv",sep="\t",index=False)
    pd.DataFrame(lung_controls).to_csv(OUT/"NSCLC_independent_anchor.tsv",sep="\t",index=False)
    pd.DataFrame(samplelist).to_csv(OUT/"spatial_patient_index.tsv",sep="\t",index=False)
    pd.concat(ids,ignore_index=True).to_parquet(OUT/"spatial_reference_calls.parquet",index=False)


if __name__=="__main__":
    with threadpool_limits(limits=3):
        main()
