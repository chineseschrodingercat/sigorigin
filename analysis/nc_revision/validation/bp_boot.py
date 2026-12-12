"""Joint patient bootstrap of paired reconstruction metrics with frozen fitted profiles and tiers."""
from common import *
from states import part
import sys,warnings
M=['direct','bp_gibbs','bp_upd','refpost','subhires']
def correlations(X,W):
    # X patients x lists x variables. Columns share the same evaluable patients and resampling weights.
    n,k,h=X.shape;g=X.reshape(n,-1)
    rr=(g[:,None,:]>g[None,:,:]).astype(float)+.5*(g[:,None,:]==g[None,:,:])
    s=W.sum(axis=1)
    ranks=W@rr.transpose(1,0,2).reshape(n,-1)
    ranks=ranks.reshape(len(W),n,k,h)-s[:,None,None,None]/2
    weighted=ranks*np.sqrt(W[:,:,None,None])
    norms=np.sqrt(np.einsum('bijk,bijk->bjk',weighted,weighted))
    with np.errstate(all='ignore'):
        nr=weighted/norms[:,None,:,:]
    rPE=np.einsum('bik,bik->bk',nr[:,:,:,0],nr[:,:,:,1])[:,:,None]
    rXP=np.einsum('bikh,bik->bkh',nr[:,:,:,2:],nr[:,:,:,0])
    rXE=np.einsum('bikh,bik->bkh',nr[:,:,:,2:],nr[:,:,:,1])
    def residual(a,b,c):
        den2=(1-b*b)*(1-c*c)
        with np.errstate(all='ignore'):
            q=np.where((1-b*b>1e-13)&(1-c*c>1e-13),(a-b*c)/np.sqrt(den2),np.nan)
        q=np.where(~np.isfinite(b)&~np.isfinite(c),a,q)
        q[s<8]=np.nan
        return q
    return residual(rXP,rXE,rPE),residual(rXE,rXP,rPE)
def run(seed='123',B=2000):
    p=pd.read_table(O/('deconv_'+seed+'_patients.tsv'),dtype={'patient':str})
    d=pd.read_table(O/('deconv_'+seed+'_lists.tsv')).reset_index(drop=True);d['row']=np.arange(len(d))
    rng=np.random.default_rng(20261211)
    rc=np.full((B+1,len(d),len(M)),np.nan);bl=rc.copy();error=[]
    for co,df in p.groupby('cohort'):
        pts=sorted(df.patient.unique())
        # Include all 24 originally sampled patients even if epithelial signal is absent.
        if co=='BRCA24':pts=sorted(pd.read_table(O/'brca_bridge_patient.tsv',dtype={'patient':str}).patient.unique())
        n=len(pts)
        print('boot',seed,co,n,flush=True)
        gg={}
        for i in d.loc[d.cohort==co].itertuples():
            g=df[df.signature==i.signature].set_index('patient').sort_index()
            pi=tuple([pts.index(y) for y in g.index])
            gg.setdefault(pi,[]).append((i.row,g[['target','epithelial']+M].to_numpy(float)))
        W=np.vstack((np.ones(n),rng.multinomial(n,np.ones(n)/n,size=B)))
        for pids,pairs in gg.items():
            rows,arr=zip(*pairs);scores=np.stack(arr,axis=1);assert np.isfinite(scores).all()
            for lo in range(0,len(W),100):
                a,b=correlations(scores,W[lo:lo+100,list(pids)])
                rc[lo:lo+100,rows,:]=a;bl[lo:lo+100,rows,:]=b
            for i in range(min(4,len(rows))):
                for it in range(0,min(B+1,6)):
                    ids=np.repeat(np.arange(len(pids)),W[it,list(pids)].astype(int))
                    ss=scores[ids,i,:]
                    for j in [0,1,2]:
                        x=part(ss[:,j+2],ss[:,0],ss[:,1],8)
                        y=part(ss[:,j+2],ss[:,1],ss[:,0],8)
                        error.append(np.allclose([x,y],[rc[it,rows[i],j],bl[it,rows[i],j]],atol=1e-9,rtol=0,equal_nan=True))
    print('direct checks',sum(error),len(error));assert all(error)
    for j,m in enumerate(M):
        np.testing.assert_allclose(rc[0,:,j],d['par_epi_'+m],rtol=0,atol=1e-9,equal_nan=True)
        np.testing.assert_allclose(bl[0,:,j],d['bleed_epi_'+m],rtol=0,atol=1e-9,equal_nan=True)
    out=[]
    def add(measure,x):
        lo,hi=ci(x[1:]);out.append(dict(**params,measure=measure,point=x[0],lo=lo,hi=hi,valid_boot=np.isfinite(x[1:]).sum()))
    for scope,g in [('combined',d[d.cohort!='BRCA24']),*list(d.groupby('cohort'))]:
        g=g[~g.control]
        for col in ['aligned_tier','label','tier_nnls','tier_median_ratio']:
            for j,m in enumerate(M):
                G=g[g[col]=='GREEN'].index.to_numpy();R=g[g[col]=='RED'].index.to_numpy()
                params=dict(seed=seed,scope=scope,grouping=col,method=m,green=len(G),red=len(R))
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    stats={}
                    for k,ids in [('green',G),('red',R)]:
                        med_rec=np.nanmedian(rc[:,ids,j],axis=1)
                        med_abs=np.nanmedian(abs(bl[:,ids,j]),axis=1)
                        med_gain=np.nanmedian(rc[:,ids,j]-rc[:,ids,0],axis=1)
                        med_change=np.nanmedian(abs(bl[:,ids,j])-abs(bl[:,ids,0]),axis=1)
                        stats[k]=[med_rec,med_abs,med_gain,med_change]
                        add(k+'_recovery',med_rec);add(k+'_abs_residual',med_abs)
                        if j:add(k+'_gain',med_gain);add(k+'_abs_change',med_change)
                    for num,key in enumerate(['recovery_G_R','residual_R_G','gain_G_R','abs_change_R_G']):
                        if j==0 and num>=2:continue
                        add(key,(stats['green'][num]-stats['red'][num])*(1 if num%2==0 else -1))
    out=pd.DataFrame(out)
    save(out,'BP_bootstrap_'+seed)
    print(out[(out.grouping=='aligned_tier')&out.scope.isin(['combined','BRCA24'])&out.method.isin(['bp_gibbs','bp_upd'])&out.measure.isin(['gain_G_R','residual_R_G','recovery_G_R','green_gain','red_gain'])][['scope','method','measure','point','lo','hi']].round(4).to_string(index=False))
if __name__=='__main__':run(*sys.argv[1:2])
