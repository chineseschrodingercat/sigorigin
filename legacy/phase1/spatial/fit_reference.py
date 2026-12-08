"""Donor-held-out lineage transfer without IFN or reserved validation genes."""
import gzip
import io
import json
from pathlib import Path
import re
import sys
import tarfile
from concurrent.futures import ThreadPoolExecutor

import anndata
import h5py
import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, diags, vstack
from sklearn.linear_model import LogisticRegression
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE/"results"
OUT.mkdir(exist_ok=True)
sys.path.insert(0,str(ROOT/"pilot"))
from atlas_coverage import as_column
from lineages import IFN

RESERVED = set("CEACAM8 CXCR1 CXCR2 FCGR3B CSF3R ELANE MPO PRTN3 MMP8 PADI4 AZU1 EPCAM CDX2 SOX9 KRT8 KRT18 KRT19 CD3D CD3E CSF1R CD68 CD163 CD274 STAT1 STAT2 IRF1 IRF7 IRF9".split())
GROUPS = {
    "Neutrophil":"N","Monocyte":"M","Macrophage":"M","Cancer cell":"E","Epithelial cell":"E","Tuft":"E",
    "T cell CD4":"T","T cell CD8":"T","gamma-delta":"T","Treg":"T","B cell":"B","GC B cell":"B",
    "Plasma IgA":"B","Plasma IgG":"B","Endothelial cell":"S","Fibroblast":"S","Pericyte":"S","Schwann cell":"S",
    "Dendritic cell":"O","Mast cell":"O","Eosinophil":"O","NK cell":"K"
}


def panels():
    prev=ROOT/"lanes/metastasis"
    crc=pd.read_csv(prev/"Marteau_features.tsv.gz",sep="\t",header=None)
    crc=set(crc.loc[crc[2].eq("Gene Expression"),1])
    f=next((ROOT/"phase0/spatial/raw/NSCLC").rglob("*.h5"))
    with h5py.File(f) as h:
        ff=h["matrix/features"]
        lung=set(ff["name"].asstr()[()][ff["feature_type"].asstr()[()]=="Gene Expression"])
    gmt=ROOT/"phase0/clinical/inputs/h.all.v2025.1.Hs.symbols.gmt"
    excluded=set(IFN)|RESERVED
    for line in gmt.read_text(encoding="utf8").splitlines():
        vals=line.split("\t")
        if vals[0] in {"HALLMARK_INTERFERON_ALPHA_RESPONSE","HALLMARK_INTERFERON_GAMMA_RESPONSE"}:
            excluded.update(vals[2:])
    exclude=lambda g: g in excluded or g.startswith(("IFI","IFN","ISG","MX","HLA-"))
    a=sorted(g for g in crc if not exclude(g))
    b=sorted(set(a)&lung)
    return {"CRC":a,"COMMON":b}


def transform(mat):
    m=mat.tocsr().astype(np.float64)
    depth=np.asarray(m.sum(axis=1)).ravel()
    m=diags(100/np.maximum(depth,1))@m
    m.data=np.log1p(m.data)
    return m,depth


def predict(clf,x,valid):
    n=x.shape[0]
    lab=np.full(n,"-",dtype="U1"); conf=np.zeros(n,dtype=np.float32)
    inds=np.flatnonzero(valid)
    for start in range(0,len(inds),50000):
        block=inds[start:start+50000]
        pp=clf.predict_proba(x[block])
        ix=pp.argmax(1)
        lab[block]=clf.classes_[ix]
        conf[block]=pp[np.arange(len(ix)),ix]
    return lab,conf


def dataset():
    pp=panels()
    with h5py.File(ROOT/"phase0/single_cell/data/MUI_Innsbruck-adata.h5ad") as h:
        obs=h["obs"]
        metadata=pd.DataFrame({k:as_column(obs[k]) for k in ["cell_type","sample_type","patient_id"]})
        symbols=pd.Series(as_column(h["var/GeneSymbol"]))
        target=[g for g in pp["CRC"] if (symbols==g).sum()==1]
        pp["CRC"]=target;pp["COMMON"]=[g for g in pp["COMMON"] if g in target]
        ids=[int(np.flatnonzero(symbols.eq(g))[0])for g in target]
        arr=anndata.io.sparse_dataset(h["layers/counts"])
        chunks=[]
        for i in range(0,len(metadata),3000):
            keep=metadata.sample_type.eq("tumor").to_numpy()[i:i+3000]
            if keep.any():
                chunks.append(arr[i:i+3000][keep][:,ids])
    meta=metadata[metadata.sample_type.eq("tumor")].reset_index(drop=True)
    meta["lineage"]=meta.cell_type.map(GROUPS).astype("string")
    assert meta.lineage.notna().all()
    return vstack(chunks).tocsr(),meta,pp


def train(mat,meta,subset,features):
    xx,dep=transform(mat[:,subset]); y=meta.lineage.to_numpy(str); people=meta.patient_id.to_numpy(str)
    rng=np.random.default_rng(20261121); selected=[]
    for (_p,_g), g in meta.loc[dep>=5].groupby(["patient_id","lineage"],observed=True,sort=True):
        idx=g.index.to_numpy();selected.extend(rng.choice(idx,min(400,len(idx)),replace=False))
    selected=np.array(selected)
    result=[];models={}
    for person in ["all",*sorted(set(people))]:
        train_index=selected if person=="all" else selected[people[selected]!=person]
        clf=LogisticRegression(C=1,max_iter=250,solver="lbfgs",random_state=20261121)
        clf.fit(xx[train_index],y[train_index],sample_weight=compute_sample_weight("balanced",y[train_index]))
        models[person]=clf
        if person!="all":
            take=people==person
            label,prob=predict(clf,xx[take],dep[take]>=5)
            result.append(pd.DataFrame(dict(patient=person,truth=y[take],pred=label,confidence=prob,identity_depth=dep[take])))
    return {"features":features,"models":models},pd.concat(result,ignore_index=True)


def validation_summary(d,cohort):
    out=[];conf=[]
    for cutoff in [0,.8]:
        called=d.confidence.ge(cutoff)&d.pred.ne("-")
        mapping=d.pred.where(called,"abstain")
        tab=d.assign(called=mapping).groupby(["patient","truth","called"],observed=True).size().rename("cells").reset_index()
        tab.insert(0,"population",cohort);tab["threshold"]=cutoff;conf.append(tab)
        for person,g in d.assign(called=mapping).groupby("patient",observed=True):
            n=g.truth.eq("N");pn=g.called.eq("N");tp=int((n&pn).sum())
            out.append(dict(population=cohort,threshold=cutoff,patient=person,n=len(g),n_neut=n.sum(),
                n_called=g.called.ne("abstain").sum(),n_predicted_neut=pn.sum(),true_neut_predictions=tp,
                ppv=tp/pn.sum() if pn.any() else np.nan,sensitivity_all_neut=tp/n.sum() if n.any() else np.nan))
    return pd.DataFrame(out),pd.concat(conf,ignore_index=True)


def external(features,clf):
    src=ROOT/"pilot/sources"
    meta=pd.read_csv(next(src.glob("*human_cell_metadata*")),sep="\t")
    tum=meta.loc[meta["Tissue"].astype(str).str.lower().eq("tumor")].copy()
    assert len(tum)==40362
    with tarfile.open(src/"GSE127465_RAW.tar") as tar:
        names=tar.getnames()
    def read_lib(record):
        library,sub=record
        member,=[name for name in names if re.search(f"_human_{library}_raw_counts.tsv.gz$",name)]
        with tarfile.open(src/"GSE127465_RAW.tar") as archive:
            data=archive.extractfile(member).read()
        wanted=set(features)|{"barcode"}
        count=pd.read_csv(io.BytesIO(data),compression="gzip",sep="\t",usecols=lambda c:c in wanted)
        df=sub[["Barcode","Patient","Major cell type"]].merge(count,left_on="Barcode",right_on="barcode",validate="one_to_one")
        assert len(df)==len(sub)
        present=set(df.columns)&set(features)
        tmp=df.reindex(columns=features,fill_value=0)
        xx,dep=transform(csr_matrix(tmp.to_numpy(float)))
        pred,confidence=predict(clf,xx,dep>=5)
        truth=df["Major cell type"].map({"tNeutrophils":"N","tMoMacDC":"MD","tT cells":"T"}).fillna(df["Major cell type"])
        return pd.DataFrame(dict(patient=df.Patient,truth=truth,pred=pred,confidence=confidence,identity_depth=dep)),present
    with ThreadPoolExecutor(max_workers=2) as pool: allr=list(pool.map(read_lib,tum.groupby("Library",observed=True)))
    return pd.concat([x[0] for x in allr],ignore_index=True), sorted(set.intersection(*[x[1] for x in allr]))


def main():
    mat,meta,pp=dataset()
    artifacts={};metrics=[];tables=[];external_geneinfo={}
    model_path=HERE/"reference_models.pkl.gz"
    previous=joblib.load(model_path) if model_path.exists() else {}
    for tag,features in pp.items():
        subset=[pp["CRC"].index(g) for g in features]
        if tag in previous and previous[tag]["features"]==features:
            model=previous[tag]
            xx,depth=transform(mat[:,subset])
            entries=[]
            people=meta.patient_id.to_numpy(str)
            for p in sorted(set(people)):
                take=people==p
                label,score=predict(model["models"][p],xx[take],depth[take]>=5)
                entries.append(pd.DataFrame(dict(patient=p,truth=meta.loc[take,"lineage"].to_numpy(str),
                    pred=label,confidence=score,identity_depth=depth[take])))
            pred=pd.concat(entries,ignore_index=True)
        else:
            model,pred=train(mat,meta,subset,features)
        artifacts[tag]=model
        z,t=validation_summary(pred,"MUI_LOPO_"+tag);metrics.append(z);tables.append(t)
        print(tag,len(features),"fit",flush=True)
    if not previous:
        joblib.dump(artifacts,model_path,compress=3)
    zili,found=external(pp["CRC"],artifacts["CRC"]["models"]["all"])
    z,t=validation_summary(zili,"GSE127465_external");metrics.append(z);tables.append(t)
    external_geneinfo["all_n"]=len(pp["CRC"]);external_geneinfo["n_found"]=len(found)
    external_geneinfo["missing"]=sorted(set(pp["CRC"])-set(found))
    (OUT/"model_feature_lists.json").write_text(json.dumps({"features":pp,"external":external_geneinfo},indent=2),encoding="utf8")
    pd.concat(metrics).to_csv(OUT/"reference_validation_per_patient.tsv",sep="\t",index=False)
    pd.concat(tables).to_csv(OUT/"reference_validation_confusion.tsv",sep="\t",index=False)
    print(pd.concat(metrics).groupby(["population","threshold"])[["ppv","sensitivity_all_neut"]].median().to_string(),flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=3):
        main()
