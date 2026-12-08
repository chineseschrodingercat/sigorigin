"""Independent renal sensitivity cohort from the all-cell author matrix in GSE242299."""
import h5py, numpy as np,pandas as pd
from scipy.sparse import csr_matrix
from salcher import D,PANEL
from extra_rank import rank_groups,BASE

def run():
    with h5py.File(D/'vilnius_atlas.h5ad') as f:
        o=f['obs']
        def decoded(name):
            return o['__categories'][name].asstr()[:][o[name][:]]
        cells=pd.DataFrame({k:decoded(k) for k in ('patient','sample','library_name','tissue','broad_cell_type','cell_group','cell_type')})
        x=f['X'];v=x['data'][:];assert np.isfinite(v).all() and (v>=0).all() and np.equal(v,np.floor(v)).all()
        mat=csr_matrix((v.astype('int32'),x['indices'][:],x['indptr'][:]),shape=x.attrs['shape'])
        tot=np.asarray(mat.sum(axis=1,dtype=np.int64)).ravel()
        # The authors store untransformed counts in X. Verify against their cell-by-cell QC field.
        lib=o['total_counts'].asstr()[:].astype(float);assert np.array_equal(tot,lib)
        genes=pd.Index(f['var/_index'].asstr()[:]);assert genes.is_unique
        select=genes.get_indexer(PANEL);assert min(select)>=0
        use=genes.isin(BASE);ref=genes[use];groups=sorted(cells.cell_group.unique())
        cells['marker_neut']=(mat[:,genes.get_indexer(['FCGR3B','CSF3R','CEACAM8','CXCR2'])]>0).sum(axis=1).A1>=2
        cells['row']=np.arange(len(cells))
        cells=cells.query('tissue=="Tumor"')
        rows=[];ranks=[]
        for patient,subset in cells.groupby('patient'):
            profiles=[]
            for group in groups:
                ids=subset.loc[subset.cell_group.eq(group),'row'].values
                s=np.asarray(mat[ids,:].sum(axis=0,dtype=np.int64)).ravel()
                profiles.append(s[use]);rows.append({'patient':patient,'lineage':group,'n_cells':len(ids),'independent_neut_gate':int(subset.loc[subset.cell_group.eq(group),'marker_neut'].sum()),'panel_umi':s[select].sum(),**dict(zip(PANEL,s[select]))})
            ranks.append(rank_groups(np.stack(profiles),ref,groups).assign(patient=patient))
        result=pd.DataFrame(rows);result['share']=result.panel_umi/result.groupby('patient').panel_umi.transform('sum')
        result.to_csv(D/'renal_Vilnius_patient_sources.tsv',sep='\t',index=False)
        rr=pd.concat(ranks,ignore_index=True);rr.to_csv(D/'renal_Vilnius_rank_sources.tsv',sep='\t',index=False)
        print('n_cells',len(cells),'patients',cells.patient.nunique(),'panel_umi',result.panel_umi.sum(),'detected per patient',(result.groupby('patient')[PANEL].sum()>0).sum(axis=1).tolist(),'neut markers>=2',cells.marker_neut.sum(),'background',len(ref))
        print('n_cells and median fraction',result.groupby('lineage').agg(c=('n_cells','sum'),p=('share','median')).round(4))
        print('rank',rr.groupby('lineage').fraction.median().round(4))
        print('leaders',result.loc[result.groupby('patient').share.idxmax(),'lineage'].value_counts().to_dict())
if __name__=='__main__':run()
