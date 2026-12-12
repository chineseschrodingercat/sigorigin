from common import *
from external_inputs import LIN
from scipy.sparse import csr_matrix
import h5py,json
def read(f,key):
 d=f[key]
 if isinstance(d,h5py.Group):
    return pd.Series(pd.Categorical.from_codes(d['codes'][:],d['categories'].asstr()[:])).astype(str).to_numpy()
 return d.asstr()[:] if d.dtype.kind in 'OS' else d[:]
def proc():
 path=D/'cellxgene/prostate.h5ad';tag='PCa24'
 with h5py.File(path,'r') as f:
    df=pd.DataFrame({s:read(f,'obs/'+s) for s in ['donor_id','sample','type','ISUP_core','pt_cancer','celltype_major_v2','celltype_minor_v2','nCount_RNA','is_primary_data']})
    assert df.is_primary_data.all()
    assert (df.type.eq('cancer')==(df.pt_cancer.astype(float)>0)).all() and (df.type.eq('cancer')==(df.ISUP_core.astype(float)>0)).all()
    assert df.groupby('sample').donor_id.nunique().max()==1
    maj={'B-cells':'B','Plasma_cells':'B','CAFs':'stroma','SMCs':'stroma','Endothelial':'stroma','Epithelial':'epithelial','Myeloid':'myeloid','PNS_glial':'other','Unassigned':'other','T-cells':'T_NK'}
    df['lin']=df.celltype_major_v2.map(maj)
    sub={'Cycling_T-cells':'T_NK','Cycling_Myeloid':'myeloid','Cycling_Epi_Basal':'epithelial','Cycling_Epi_Club':'epithelial','Cycling_Epi_Luminal':'epithelial'}
    df.loc[df.celltype_major_v2=='Cycling','lin']=df.celltype_minor_v2.map(sub)
    assert df.lin.notna().all()
    keys=df.loc[df.type=='cancer'].copy()
    pids=sorted(keys.donor_id.unique())
    assert len(pids)==24 and len(keys)==39755 and keys['sample'].nunique()==31
    j=f['raw/X'];shape=j.attrs['shape'];assert j.attrs['encoding-type']=='csr_matrix'
    x=csr_matrix((j['data'][:],j['indices'][:],j['indptr'][:]),shape=shape)
    assert (x.data>=0).all() and (x.data==x.data.astype('int32')).all()
    ct=np.asarray(x.sum(axis=1,dtype=np.int64)).ravel().astype(np.int64)
    aux=df.assign(raw_ct=ct,ratio=ct/df.nCount_RNA,features=np.diff(x.indptr))
    print(aux.groupby('type').agg({'nCount_RNA':'sum','raw_ct':'sum','ratio':['min','median','max']}))
    save(aux.groupby(['type','donor_id','sample']).agg(n=('nCount_RNA','size'),raw=('raw_ct','sum'),ncount=('nCount_RNA','sum'),within_med=('ratio','median')).reset_index(),tag+'_count_qc')
    print('counts',shape,x.data.sum(dtype=np.float64),'n differentiated obs raw totals',int((df.nCount_RNA!=np.asarray(x.sum(axis=1)).ravel()).sum()))
    ids=keys.donor_id.map(pids.index).to_numpy()*7+keys.lin.map(LIN.index).to_numpy()
    grouping=csr_matrix((np.ones(len(ids),np.int64),(ids,keys.index)),shape=(len(pids)*7,len(df)))
    totals=(grouping@x).toarray()
    assert (totals==totals.astype('int64')).all() and totals.sum()==x[keys.index].data.sum(dtype=np.float64)
    keys=keys.assign(umi=ct[keys.index])
    assert ct[keys.index].sum()==totals.sum()
    save(keys.groupby(['donor_id','sample','celltype_major_v2','celltype_minor_v2','lin']).umi.agg(['size','sum']).reset_index(),tag+'_mapping')
    save(df.groupby(['donor_id','type']).agg(cores=('sample','nunique'),cells=('sample','size')).reset_index(),tag+'_sample_flow')
    for label,field in [(tag,'gene_name'),(tag+'_features','feature_name')]:
        genes=read(f,'raw/var/'+field)
        d=pd.DataFrame(totals.T,index=genes).groupby(level=0,sort=False).sum()
        mat=d.to_numpy().T.reshape(len(pids),7,len(d)).astype('int64')
        np.savez_compressed(O/(label+'_umi.npz'),mat=mat,genes=d.index.to_numpy(dtype=str),donors=pids,lin=LIN)
        print(label,mat.shape,mat.sum(),mat.sum(axis=(0,2)))
def main():
 proc()
 from transfer import calculate,domains
 for tag in ['PCa24','PCa24_features']:
    domains[tag]='Prostate';calculate(tag)
 z=np.load(O/'PCa24_umi.npz')
 ds={'PCa24':(pd.Index(z['genes']),dict(zip(z['donors'],z['mat'])))}
 import states, programs
 states.EXT=['PCa24'];states.inputs=lambda:ds
 # The original targets are not used in the standalone extension.
 v=states.compute();states.summary(v)
 d,a=programs.prep()
 dd=programs.ev(('PCa24',*ds['PCa24'],d));programs.summarize(dd,d,a)
if __name__=='__main__':
 # route additional results to original-free names
 import states,programs
 def additional(df,name):save(df,'PCa24_'+name)
 states.save=additional;programs.save=additional
 main()
