"""Exact hypergeometric expectations, no stochastic reads or cell-level inference."""
from hiris import *
from scipy.special import gammaln
from scipy.stats import hypergeom
def detection(t,v,d):
    # Each count v among t total molecules. Probability no hit in d draws.
    with np.errstate(all='ignore'):
        logp0=gammaln(t-v+1)+gammaln(t-d+1)-gammaln(t+1)-gammaln(t-v-d+1)
        hit=-np.expm1(logp0)
    hit=np.where(v==0,0.,np.where(t-v<d,1.,hit))
    assert np.isfinite(hit).all() and hit.min()>=-1e-8 and hit.max()<=1+1e-8
    return hit
def run():
    t=pd.read_table(O/'HIRIS_design.tsv');t=t[t.matched]
    rows=[];e=[];se=members['NeutIFN-15']
    for s in t.itertuples():
        with h5py.File(F/s.Name) as h:
            a=h['matrix'];ct=a['observations']['celltype.l1'].asstr()[:];g=a['features']['name'].asstr()[:]
            rows_ids=np.flatnonzero(np.isin(g,se));assert len(np.unique(g[rows_ids]))==len(rows_ids)==15
            C=csc_matrix((a['data'][:],a['indices'][:].astype('int32'),a['indptr'][:].astype('int32')),shape=tuple(a['shape'][:]))
            mat=C[rows_ids,:].toarray().T.astype(np.int64)
            tot=a['observations']['n_umis'][:].astype(np.int64)
            assert (mat.sum(1)<=tot).all()
            ann={s.gate:np.isin(ct,GATES[s.gate])}
            if s.gate=='Tcell':ann.update({'CD4':ct=='CD4 T','CD8':ct=='CD8 T'})
            for gate,msk in ann.items():
                for depth in (500,1000,2000):
                    ok=msk&(tot>=depth);n=ok.sum();m=msk.sum()
                    assert n>=10
                    sub=mat[ok];N=tot[ok,None]
                    pro=detection(N,sub,depth)
                    small=1-hypergeom.pmf(0,N[:6],sub[:6],depth)
                    e.append(np.max(abs(small-pro[:6])))
                    sums=pro.sum(1)
                    rows.append(dict(sample=s.sample,donor=s.donor,gate=gate,treatment=s.treatment,umi=depth,m=m,n=n,fraction=n/m,genes_median=np.median(sums),genes_mean=sums.mean(),original_median=np.median((sub>0).sum(axis=1))))
        print(s.sample,s.gate,flush=True)
    q=pd.DataFrame(rows);save(q,'HIRIS_thinning')
    print('max hypergeom deviation',np.max(e));assert np.max(e)<1e-7
    z=[]
    for (gate,depth),df in q.groupby(['gate','umi']):
        u=df.pivot(index='donor',columns='treatment',values='genes_median')
        assert u.shape==(5,2) and u.notna().all().all()
        z.append(dict(gate=gate,umi=depth,n_min=df.n.min(),n_total=df.n.sum(),prop_all=df.n.sum()/df.m.sum(),prop_min=df.fraction.min(),before=u['none'].median(),after=u.IFNb.median(),**stats(u.IFNb-u['none'])))
    a=pd.DataFrame(z);save(a,'HIRIS_thinning_summary')
    print(a.round(4).to_string(index=False))
if __name__=='__main__':run()
