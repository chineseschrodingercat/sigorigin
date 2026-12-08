"""Patient-level sums of NeutIFN-15 raw UMIs from granulocyte-inclusive UKIM-V lung tumors."""
from pathlib import Path
import sys
import h5py
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from fetch_atlas import D
PANEL="IFIT1 MX1 HERC5 IFI6 ISG15 IFIT3 RSAD2 GBP1 IFIT2 XAF1 PARP9 UBE2L6 IRF7 PARP14 APOL6".split()
def column(g):
    if isinstance(g,h5py.Dataset):return g.asstr()[:]
    labels=g["categories"].asstr()[:]
    idx=g["codes"][:];return np.where(idx>=0,labels[idx],"")
def run(atlas):
    with h5py.File(D/(atlas+'.h5ad')) as f:
        o=pd.DataFrame({k:column(f["obs"][k]) for k in ("study","dataset","origin","donor_id","sample","ann_coarse","ann_fine","assay")})
        subset=o.study.str.contains("UKIM",case=False,regex=False)&o.origin.eq("tumor_primary")
        print(pd.crosstab(o.loc[subset,"dataset"],o.loc[subset,"assay"]))
        groups={"Neutrophils":"Neutrophil","Epithelial cell":"Epithelial","Macrophage/Monocyte":"Other myeloid","cDC":"Other myeloid","pDC":"Other myeloid","B cell":"B/plasma","Plasma cell":"B/plasma","T cell":"T/NK","NK cell":"T/NK","Mast cell":"Other","Endothelial cell":"Stromal","Stromal":"Stromal"}
        names=pd.Index(column(f["raw/var/feature_name"]));assert all((names==g).sum()==1 for g in PANEL)
        idx=names.get_indexer(PANEL)
        X=f["raw/X"];assert X.attrs['encoding-type']=='csr_matrix';p=X['indptr'][:]
        sub_rows=np.flatnonzero(subset)
        full_profiles={}
        breaks=np.flatnonzero(np.diff(sub_rows)>1)+1
        blocks=np.split(sub_rows,breaks);pieces=[]
        for block in blocks:
            for start in range(block[0],block[-1]+1,3000):
                stop=min(start+3000,block[-1]+1);left,right=p[start],p[stop];v=X['data'][left:right];assert np.isfinite(v).all() and np.equal(v,np.floor(v)).all() and (v>=0).all()
                cm=csr_matrix((v,X['indices'][left:right],p[start:stop+1]-left),shape=(stop-start,len(names)))
                u=pd.DataFrame(cm[:,idx].toarray().astype('int64'),columns=PANEL)
                m=o.iloc[start:stop].reset_index(drop=True)
                m['lineage']=m['ann_coarse'].map(groups)
                assert not m.lineage.isna().any(),m[m.lineage.isna()].ann_coarse.unique()
                for k,ridx in m.groupby(["donor_id","lineage"]).indices.items():
                    if k not in full_profiles:full_profiles[k]=np.zeros(len(names),dtype=np.int64)
                    full_profiles[k]+=np.asarray(cm[ridx].sum(axis=0,dtype=np.int64)).ravel()
                pieces.append(pd.concat([m,u],axis=1).assign(n_cells=1).groupby(['donor_id','sample','dataset','lineage'],as_index=False)[PANEL+['n_cells']].sum())
        tallies=pd.concat(pieces).groupby(['donor_id','sample','dataset','lineage'],as_index=False)[PANEL+['n_cells']].sum()
        tallies.to_csv(D/(atlas+'_UKIM_gene_counts.tsv'),sep='\t',index=False)
        by=tallies.groupby(['donor_id','lineage'],as_index=False)[PANEL+['n_cells']].sum()
        by['panel_umi']=by[PANEL].sum(axis=1)
        by['fraction']=by.panel_umi/by.groupby('donor_id').panel_umi.transform('sum')
        from fixed_rank import attribute
        original=Path(__file__).with_name('paired_background_genes.txt').read_text().splitlines()
        background=names.isin(original)&~names.duplicated(keep=False)
        restricted=names[background];target=restricted.get_indexer(PANEL);assert min(target)>=0
        score_rows=[]
        for donor in by.donor_id.unique():
            families=['Neutrophil','Other myeloid','Epithelial','T/NK','B/plasma','Stromal','Other']
            profile=np.array([full_profiles.get((donor,k),np.zeros(len(names),dtype=np.int64))[background] for k in families])
            zero,observed,pieces,_=attribute(profile,target)
            for family,v in zip(families,pieces):score_rows.append((donor,family,len(restricted),zero,observed,v,v/(observed-zero)))
        sr=pd.DataFrame(score_rows,columns=['donor_id','lineage','shared_genes','zero','observed','score_increment','fraction'])
        sr.to_csv(D/(atlas+'_UKIM_rank_attribution.tsv'),sep='\t',index=False)
        print('rank background',len(restricted),'medians',sr.groupby('lineage').fraction.median().round(4).to_dict(),'leaders',sr.loc[sr.groupby('donor_id').fraction.idxmax(),'lineage'].value_counts().to_dict())
        by.to_csv(D/(atlas+'_UKIM_patient_fractions.tsv'),sep='\t',index=False)
        print('donors',by.donor_id.nunique(),'cells',by.n_cells.sum(),'genes per donor',tallies.groupby('donor_id')[PANEL].sum().gt(0).sum(axis=1).value_counts().to_dict());print(by.groupby('lineage').agg(cells=('n_cells','sum'),median=('fraction','median')));print('leaders',by.loc[by.groupby('donor_id').fraction.idxmax(),'lineage'].value_counts().to_dict())
if __name__=='__main__':run(sys.argv[1])
