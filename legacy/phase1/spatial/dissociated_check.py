"""Apply the unchanged spatial marker rule to independent cells in the BD assay."""
import sys
import anndata
import h5py
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import fit_reference as ref
sys.path.insert(0,str(ref.ROOT/"phase0/spatial"))
import analyze_spatial as first


def main():
    model=joblib.load(ref.HERE/"reference_models.pkl.gz")["CRC"]
    fields=model["features"]
    markers=sorted(set(first.NMARK+first.MMARK+first.TMARK+["EPCAM","CDX2","SOX9"]))
    with h5py.File(ref.ROOT/"phase0/single_cell/data/MUI_Innsbruck-adata.h5ad") as h:
        symbols=pd.Series(ref.as_column(h["var/GeneSymbol"]))
        take=fields+[g for g in markers if g not in fields and symbols.eq(g).sum()==1]
        indices=[int(np.flatnonzero(symbols.eq(g))[0]) for g in take]
        obs=h["obs"]
        meta=pd.DataFrame({k:ref.as_column(obs[k]) for k in ["patient_id","cell_type","sample_type"]})
        matrix=anndata.io.sparse_dataset(h["layers/counts"])
        entries=[]
        for i in range(0,len(meta),3000):
            m=meta.iloc[i:i+3000]
            keep=m.sample_type.eq("tumor")
            if not keep.any():continue
            rows=m[keep]
            raw=matrix[i:i+3000][keep.to_numpy()]
            reduced=raw[:,indices].tocsr()
            xx,depth=ref.transform(reduced[:,:len(fields)])
            rawmarkers=[g for g in markers if g in take]
            counts=pd.DataFrame(reduced[:,[take.index(g) for g in rawmarkers]].toarray(),columns=rawmarkers)
            counts=counts.reindex(columns=first.ALL_MARKERS,fill_value=0)
            gate,_=first.gate(counts,"CRC")
            pred=np.full(len(rows),"-","U1");hi=np.zeros(len(rows),dtype=bool)
            for person in rows.patient_id.unique():
                k=np.flatnonzero(rows.patient_id.eq(person).to_numpy())
                p,conf=ref.predict(model["models"][person],xx[k],depth[k]>=5)
                pred[k]=p;hi[k]=conf>=.8
            truth=rows.cell_type.map(ref.GROUPS).to_numpy(str)
            agreed=hi&(pred==truth)
            entries.append(pd.DataFrame(dict(patient=rows.patient_id.to_numpy(),truth=truth,agreed=agreed,
                CEACAM8=counts.CEACAM8.gt(0),CXCR1=counts.CXCR1.gt(0),CXCR2=counts.CXCR2.gt(0),
                old_neut=gate=="N",total=np.asarray(raw.sum(axis=1)).ravel(),identity_depth=depth)))
    dd=pd.concat(entries,ignore_index=True)
    allout=[]
    for label,df in [("author",dd),("author_and_ref",dd[dd.agreed])]:
        df=df[df.total>=5]
        a=df.groupby(["patient","truth"],observed=True).agg(cells=("total","size"),
                 CEACAM8=("CEACAM8","sum"),CXCR1=("CXCR1","sum"),CXCR2=("CXCR2","sum"),
                 old_neut=("old_neut","sum"),median_depth=("total","median")).reset_index()
        a.insert(0,"identity",label);allout.append(a)
    pd.concat(allout,ignore_index=True).to_csv(ref.OUT/"BD_dissociated_marker_counts.tsv",sep="\t",index=False)


if __name__=="__main__":
    with threadpool_limits(limits=2):
        main()
