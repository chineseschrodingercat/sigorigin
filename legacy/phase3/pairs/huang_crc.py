"""Recover only the primary Huang study rows; retain separate tumor, adjacent and normal biopsies."""
import json
import fsspec,h5py,numpy as np,pandas as pd
from scipy.sparse import csr_matrix
from crc_independent_coverage import r,u,metadata
from czi_labels import decode
from hnscc_count import panels

d=metadata()
st=d.loc[d.study_id.eq('Huang_2024_Nat_Cancer')].copy()
assert st.matrix_type.eq('raw counts').all() and len(st)==st.index.max()-st.index.min()+1
glist=list(dict.fromkeys(sum(list(panels.values()),[])))
save=r/'Huang_raw_target_by_cell.npz'
if not save.exists():
    with fsspec.open(u,block_size=8*1024**2,cache_type='blockcache').open() as f,h5py.File(f) as h:
        g=np.asarray(decode(h['raw']['var']['GeneSymbol']))
        pos=[np.flatnonzero(g==s)[0] if (g==s).sum()==1 else -1 for s in glist]
        genomic=[n for n,p in zip(glist,pos) if p>=0]; icols=[p for p in pos if p>=0]
        print('target',len(g),list(set(glist)-set(genomic)),flush=True)
        assert set(panels['IFN15']).issubset(genomic)
        X=h['raw']['X']; assert X.attrs['encoding-type']=='csr_matrix'
        matrices=[]; depths=[]
        for lo in range(st.index.min(),st.index.max()+1,5000):
            hi=min(st.index.max()+1,lo+5000);p=X['indptr'][lo:hi+1]
            j=X['indices'][p[0]:p[-1]];v=X['data'][p[0]:p[-1]]
            assert (v>=0).all() and (np.floor(v)==v).all()
            block=csr_matrix((v,j,p-p[0]),shape=(hi-lo,len(g)))
            matrices.append(block[:,icols].toarray().astype(np.int32))
            depths.append(np.asarray(block.sum(axis=1)).ravel().astype(np.int32))
            print(hi,st.index.max()+1,flush=True)
    np.savez_compressed(save,row=st.index.to_numpy(),genes=genomic,counts=np.vstack(matrices),umi=np.concatenate(depths))
data=np.load(save); assert np.array_equal(st.index.to_numpy(),data['row'])
for name,genes in panels.items():st[name]=data['counts'][:,np.isin(data['genes'],genes)].sum(axis=1)
st['raw_umi']=data['umi']
st['neut']=st.cell_type_middle_crc_atlas.eq('Neutrophil')
st['mmd']=st.cell_type_middle_crc_atlas.isin(['Monocyte','Macrophage','Dendritic cell'])
imm=['CD8','CD4','Plasma cell','B cell','Macrophage','Mast cell','Neutrophil','Treg','Dendritic cell','Monocyte','NK','gamma-delta','ILC','Eosinophil','NKT','Platelet']
rec=[]
for (patient,sample),s in st.groupby(['donor_id','sample_id'],observed=True):
    for name,v in [('captured',s),('immune',s[s.cell_type_middle_crc_atlas.isin(imm)])]:
        for label,gs in panels.items():
            n=v.neut
            rec.append(dict(patient=patient,sample=sample,site=sample[-1],denominator=name,panel=label,genes_measured=len(set(gs)&set(data['genes'])),n_cells=len(v),
                n_neut=n.sum(),n_mmd=v.mmd.sum(),total_target=v[label].sum(),neut_target=v.loc[n,label].sum(),neut_share=v.loc[n,label].sum()/v[label].sum(),
                neut_cell_frac=n.mean(),neut_umi_fraction=v.loc[n,'raw_umi'].sum()/v.raw_umi.sum()))
a=pd.DataFrame(rec);a.to_csv(r/'Huang_9_specimens_panel_sources.tsv',sep='\t',index=False)
print(a.query("panel=='IFN15' and denominator=='immune'")[['patient','site','n_cells','n_neut','n_mmd','neut_share']].to_string(index=False))
