from common import *
from external_inputs import LIN
import hashlib
def read_atlas(check=True):
    # Preserve the row order of each assay and gene names; no cross-platform union.
    path=SOURCE/'validation/atlas_umi.npz'
    if os.environ.get('SIGORIGIN_REBUILD_ATLAS')=='1':return read_external_atlas(check)
    with np.load(path,allow_pickle=False) as a:
        store={}
        for key in a.files:
            if not key.endswith('_counts'):continue
            co=key[:-7]
            store[co]=(pd.Index(a[co+'_genes']),dict(zip(a[co+'_patients'].tolist(),a[key],strict=True)))
        assert len(store)==10 and sum(len(x[1]) for x in store.values())==145
        return store

def read_external_atlas(check=True):
 store={};files=[]
 def add(co,p,genes,cnts):
    gi=pd.Index(genes)
    assert gi.is_unique and cnts.shape==(7,len(gi))
    if not np.allclose(np.round(cnts),cnts,atol=1e-8,rtol=0):raise ValueError((co,p,'noninteger',np.max(abs(cnts-np.round(cnts)))))
    assert cnts.min()>=0 and cnts.sum()>0
    if co not in store:store[co]=(gi,{})
    assert store[co][0].equals(gi)
    store[co][1][str(p)]=cnts.astype(np.int64)
 f=ROOT/'archive/original_layout/phase3/score_bridge/lineage_profiles.npz';files.append(f)
 a=np.load(f,allow_pickle=True)
 idx=pd.DataFrame(a['keys'],columns=['co','p','t','lin']);mat=a['counts'];gs=a['genes'].astype(str)
 for (co,p),df in idx[idx.t=='tumor'].groupby(['co','p']):
    add(co,p,gs,pd.DataFrame(mat[df.index],index=df.lin).reindex(LIN,fill_value=0).to_numpy())
 for name in ['BRCA_Wu','ccRCC_Vilnius','HGSOC_Ovarian','HNSCC_Bill','NSCLC_Salcher','PDAC_Steele_SingleR','Bladder_Tran_SingleR']:
    f=ROOT/'data/pan_literature_20261209/atlas_pseudobulks'/(name+'.npz');files.append(f)
    a=np.load(f,allow_pickle=True)
    if 'lineages' in a:assert a['lineages'].tolist()==LIN
    gs=a['genes'].astype(str)
    for (co,p,t),cnt in zip(a['keys'],a['counts'],strict=True):
        if t=='tumor':add(co,p,gs,cnt)
 f=ROOT/'data/tumor_attribution/melanoma_BT_lineage_pseudobulk.tsv.gz';files.append(f)
 pb=pd.read_table(f,index_col=0)
 mp={'Neutrophil':0,'Myeloid':1,'Malignant':2,'T/NK':3,'B/plasma':4,'Stromal':5,'Endothelial':5,'Conflicting':6,'Unassigned':6}
 for p in sorted({s.split('__')[0] for s in pb}):
    mat=np.zeros((7,len(pb)))
    for c in pb:
        samp,lab=c.split('__')
        if samp==p:mat[mp[lab]]+=pb[c].to_numpy()
    add('Melanoma',p,pb.index,mat)
 if check:
    f0=patient_table()
    keys=set(zip(f0.cohort,f0.patient))
    assert {(co,p) for co,(gs,mm) in store.items() for p in mm}==keys and len(keys)==145
    save(pd.DataFrame([dict(file=str(f.relative_to(ROOT)),sha256=hashlib.sha256(f.read_bytes()).hexdigest()) for f in files]),'atlas_input_sha')
 return store
if __name__=='__main__':
 for co,(gi,mm) in read_atlas().items():print(co,len(mm),len(gi),sum(v.sum() for v in mm.values()))
