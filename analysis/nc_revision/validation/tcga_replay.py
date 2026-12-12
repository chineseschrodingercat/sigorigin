"""Patient-level tissue data replay, retaining the archive's original single-precision scoring."""
from common import *
import sys,hashlib
sys.path.insert(0,str(REPO/'tools/sigorigin'))
from sigorigin.audit import HGNC_ALIAS_MAP
base=ROOT/'temp/route2_tcga_deconv'
seen={'BLCA','BRCA','COAD','READ','HNSC','SKCM','LUAD','LUSC','OV','PAAD','KIRC'}
other={'GBM','LGG','MESO','PCPG','SARC','SKCM','TGCT','UVM'}
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def assemble():
    sources=['tcga_eb_8620_cache.npz','TCGA_ABSOLUTE_purity.tsv','TCGA_CDR_survival.tsv','TCGA_all_leuk_estimate.masked.20170107.tsv']
    save(pd.DataFrame([dict(file=s,sha256=sha(base/s),bytes=(base/s).stat().st_size) for s in sources]),'TCGA_local_inputs')
    z=np.load(base/sources[0],allow_pickle=True)
    a=z['expr_mat'];genes=pd.Index(z['genes'].astype(str));ids=pd.Index(z['samples'].astype(str))
    assert a.shape==(20501,8620) and genes.is_unique and ids.is_unique and ids.str[:12].is_unique and ids.str.endswith('-01').all()
    assert np.isfinite(a).all()
    p=pd.read_table(base/sources[1]);p=p[p['call status'].eq('called')&p.purity.notna()].copy()
    p['id']=p['array'].astype(str).str[:15]
    c=pd.read_table(base/sources[2],low_memory=False).rename(columns={'cancer type abbreviation':'cancer'})
    c['id']=c['sample'].astype(str).str[:15]
    m=pd.read_table(base/sources[3],header=None,names=['ct','barcode','leuk']);m['id']=m.barcode.astype(str).str[:15]
    m.leuk=pd.to_numeric(m.leuk,errors='coerce');m=m[m.leuk.notna()]
    for df,col in [(p,'purity'),(c,'cancer'),(m,'leuk')]:
        g=df[df.id.isin(ids)].groupby('id')[col]
        print(col,len(g),g.size().gt(1).sum(),'distinct if duplicated',(g.nunique()>1).sum(),flush=True)
        if col=='cancer':assert (g.nunique()==1).all()
    cov=pd.DataFrame(index=ids)
    cov['purity']=p.drop_duplicates('id').set_index('id').purity
    cov['cancer']=c.drop_duplicates('id').set_index('id').cancer
    cov['leuk']=m.groupby('id').leuk.median()
    assert cov[['purity','cancer']].notna().all().all() and cov.cancer.nunique()==30
    assert cov.leuk.count()==8577
    counts=cov.groupby('cancer').agg(n_purity=('purity','size'),n_methyl=('leuk','count'))
    counts['carcinoma']=~counts.index.isin(other)
    counts['represented']=counts.index.isin(seen)
    print(counts.groupby(['carcinoma','represented']).sum())
    save(counts.reset_index(),'TCGA_denominators')
    return a,genes,cov.reset_index(drop=True),counts
def do():
    X,G,C,num=assemble()
    print('matrix',X.shape,X.dtype,flush=True)
    y=np.empty(X.shape,dtype=np.float32)
    for j in range(X.shape[1]):y[:,j]=rankdata(X[:,j],method='average')/len(G)
    old=tab('tcga_141sigs_dual_dna_audit').set_index('signature')
    assert set(old.index)==set(catalog.index)
    row=[];ck=[];w=[]
    ind={ct:np.flatnonzero(C.cancer==ct) for ct in num.index}
    for s in old.index:
        ix=[]
        for name in members[s]:
            g=name if name in G else HGNC_ALIAS_MAP.get(name,name)
            if g in G and G.get_loc(g) not in ix:ix.append(G.get_loc(g))
        assert len(ix)==old.loc[s,'n_genes_tcga'] and len(ix)>=2
        sub=X[ix];val=y[ix].mean(axis=0)
        for ct,t in ind.items():
            xx=sub[:,t];zz=((xx-xx.mean(axis=1,keepdims=True))/np.maximum(xx.std(axis=1,keepdims=True),1e-6)).mean(axis=0)
            p=C.purity.to_numpy()[t];lk=C.leuk.to_numpy()[t]
            good=np.isfinite(lk)
            row.append(dict(cancer=ct,signature=s,measured=len(ix),carcinoma=ct not in other,sc=ct in seen,
                pur=rho(val[t],p),pur_zscore=rho(zz,p),meth_leuk=rho(val[t][good],lk[good]) if good.sum()>=20 else np.nan))
    allrows=pd.DataFrame(row);save(allrows,'TCGA_by_cancer')
    e=allrows[allrows.carcinoma]
    res={}
    for name,h in [('tcga22',e),('tcga10_seen',e[e.sc]),('tcga12_unseen',e[~e.sc])]:
        for x in ['pur','meth_leuk']+(['pur_zscore'] if name=='tcga22' else []):
            k=name+'_rho_'+x
            r=h.groupby('signature')[x].median().reindex(old.index)
            res[k]=r
            ck.extend([dict(signature=s,field=k,expected=b,calculated=f,abs_diff=abs(b-f)) for s,b,f in zip(old.index,old[k],r)])
    q=pd.DataFrame(ck);save(q,'TCGA_archived_comparison')
    print('max abs',q.groupby('field').abs_diff.max(),flush=True)
    out=pd.DataFrame(res);out['epi']=old.sc_pct_epi_leads
    for f,col in [('in_fig2d_single_lineage_nonepi','pur'),('in_fig2e_single_lineage_immune','meth_leuk')]:
        v=out[old[f]]
        for ds in ['tcga22','tcga10_seen','tcga12_unseen']:
            print(col,ds,len(v),rho(v.epi,v[ds+'_rho_'+col]))
    assert len(q)==987 and q.abs_diff.notna().all() and q.abs_diff.max()<1e-7
if __name__=='__main__':do()
