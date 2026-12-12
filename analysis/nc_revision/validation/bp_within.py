"""Conditional panel-level associations for matched parent, cohort and patient mask."""
from bp_boot import *
from scipy.stats import rankdata
def wcor(a,b):
    z=np.isfinite(a)&np.isfinite(b)
    def center(v):
        x=rankdata(np.where(z,v,np.nan),axis=1,nan_policy='omit')
        x=np.nan_to_num(x-(z.sum(1)[:,None]+1)/2)
        return x/np.sqrt((x**2).sum(1)[:,None])
    with np.errstate(all='ignore'):
        u=(center(a)*center(b)).sum(1)
    return np.where(z.sum(1)<3,np.nan,u)
def calc(seed=123,B=2000):
    q=pd.read_table(O/f'deconv_{seed}_patients.tsv',dtype={'patient':str}).query('~control')
    w=pd.read_table(O/f'deconv_{seed}_lists.tsv').query('~control')
    u=tab('loco_with_bulk_fhat_and_medratio').set_index(['held_out_cancer','signature'])
    cr={'CRC':'CRC','NSCLC_Salcher':'NSCLC','BRCA24':'Breast'}
    rng=np.random.default_rng(20261211);T={};rec=[]
    for cohort,g in q.groupby('cohort'):
        ids=sorted(g.patient.unique()) if cohort!='BRCA24' else sorted(pd.read_table(O/'brca_bridge_patient.tsv',dtype={'patient':str}).patient.unique())
        n=len(ids)
        W=np.vstack((np.ones(n),rng.multinomial(n,np.ones(n)/n,size=B)))
        samp=np.repeat(np.tile(np.arange(n),B+1),W.astype(int).ravel()).reshape(B+1,n)
        for par,z in g.groupby('parent'):
            k=sorted(z.signature.unique());j=sorted(z.patient.unique())
            assert len(z)==len(k)*len(j) and not z.duplicated(['signature','patient']).any()
            def vals(key):return z.pivot(index='patient',columns='signature',values=key).reindex(index=j,columns=k).to_numpy()
            ind=[ids.index(y) for y in j]
            p=w[w.cohort.eq(cohort)].set_index('signature').loc[k]
            sc=np.stack([vals(key) for key in ['target','epithelial','direct','bp_gibbs']],axis=2)
            padded=np.full((n,len(k)),np.nan);padded[ind]=vals('molecular')
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                share=np.nanmedian(padded[samp],axis=1)
            np.testing.assert_allclose(share[0],p.aligned_share,atol=1e-10,rtol=0,equal_nan=True)
            rc=[];ab=[]
            for i in range(0,len(W),100):
                a,b=correlations(sc,W[i:i+100,ind]);rc.append(a);ab.append(b)
            rc=np.concatenate(rc);ab=np.concatenate(ab)
            for j1,label in enumerate(['direct','bp_gibbs']):
                np.testing.assert_allclose(rc[0,:,j1],p['par_epi_'+label],atol=1e-9,rtol=0,equal_nan=True)
                np.testing.assert_allclose(ab[0,:,j1],p['bleed_epi_'+label],atol=1e-9,rtol=0,equal_nan=True)
            old=np.asarray([u.loc[(cr[cohort],s),'tr_bal_leads_univ'] for s in k])
            for mode,x in [('measured',share),('prior',np.broadcast_to(old,share.shape)),('bulk_prediction',np.broadcast_to(p.share_median_ratio.to_numpy(),share.shape))]:
                for met,y in [('recovery',rc[:,:,1]),('abs_residual',abs(ab[:,:,1])),('gain',rc[:,:,1]-rc[:,:,0])]:
                    r=wcor(x,y)
                    assert np.isclose(rho(x[0],y[0]),r[0])
                    T[cohort,par,mode,met]=r
                    rec.append(dict(seed=seed,cohort=cohort,parent=par,proxy=mode,measure=met,n=len(k),n_patients=len(j),n_finite=np.sum(np.isfinite(y[0])),rho=r[0],lo=ci(r[1:])[0],hi=ci(r[1:])[1],boot_valid=np.isfinite(r[1:]).sum()))
    r=pd.DataFrame(rec);assert len(r)==14*9
    agg=[]
    def pooled(h,scope):
        for (mode,met),g in h.groupby(['proxy','measure']):
            sums=np.stack([T[m.cohort,m.parent,mode,met] for m in g.itertuples()])
            rs=sums.mean(axis=0)  # missing stratum makes the replicate ineligible
            lo,hi=ci(rs[1:])
            agg.append(dict(seed=seed,cohort=scope,proxy=mode,measure=met,n_strata=len(g),n_rows=int(g.n.sum()),positive=int((g.rho>0).sum()),rho=rs[0],lo=lo,hi=hi,boot_valid=int(np.isfinite(rs[1:]).sum())))
    for co,h in r.groupby('cohort'):pooled(h,co)
    pooled(r[r.cohort!='BRCA24'],'combined')
    save(r,f'BP_conditional_{seed}')
    p=pd.DataFrame(agg);save(p,f'BP_conditional_summary_{seed}')
    print(p.query("proxy=='measured' or (cohort in ['BRCA24','combined'] and measure=='gain')").round(4).to_string(index=False))
if __name__=='__main__':
    for seed in [123,20261211,42531]:calc(seed)
