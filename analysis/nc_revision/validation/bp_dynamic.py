"""Sensitivity to reassigning measured molecular tiers within patient resamples, fixed fits."""
from bp_boot import *
import json
def run(seed,B=2000):
    p=pd.read_table(O/('deconv_'+seed+'_patients.tsv'),dtype={'patient':str})
    d=pd.read_table(O/('deconv_'+seed+'_lists.tsv')).reset_index(drop=True);d['row']=np.arange(len(d))
    d['study']=d.signature.map(catalog.primary_study_unit)
    cr={'CRC':'CRC','NSCLC_Salcher':'NSCLC','BRCA24':'Breast'}
    old=tab('loco_with_bulk_fhat_and_medratio').set_index(['held_out_cancer','signature'])
    d['prior']=[old.loc[(cr[x.cohort],x.signature),'tl_univ'] if not x.control else None for x in d.itertuples()]
    rng=np.random.default_rng(20261211)
    rc=np.full((B+1,len(d),len(M)),np.nan);bl=rc.copy()
    share=np.full((B+1,len(d)),np.nan)
    for co,df in p.groupby('cohort'):
        pts=sorted(df.patient.unique()) if co!='BRCA24' else sorted(pd.read_table(O/'brca_bridge_patient.tsv',dtype={'patient':str}).patient.unique())
        n=len(pts);gg={}
        for i in d.loc[d.cohort==co].itertuples():
            g=df[df.signature==i.signature].set_index('patient').sort_index()
            pi=tuple([pts.index(y) for y in g.index])
            gg.setdefault(pi,[]).append((i.row,g[['target','epithelial']+M].to_numpy(float),g.molecular.to_numpy()))
        W=np.vstack((np.ones(n),rng.multinomial(n,np.ones(n)/n,size=B)))
        for pids,pairs in gg.items():
            rows,arr,meas=zip(*pairs);scores=np.stack(arr,axis=1);z=np.stack(meas,axis=1)
            ww=W[:,list(pids)]
            for lo in range(0,len(W),100):
                a,b=correlations(scores,ww[lo:lo+100])
                rc[lo:lo+100,rows,:]=a;bl[lo:lo+100,rows,:]=b
            zpad=np.full((n,len(rows)),np.nan)
            zpad[list(pids)]=z
            ids=np.repeat(np.tile(np.arange(n),len(W)),W.astype(int).ravel()).reshape(len(W),n)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                share[:,rows]=np.nanmedian(zpad[ids],axis=1)
    np.testing.assert_allclose(share[0],d.aligned_share,atol=1e-10,rtol=0,equal_nan=True)
    assert np.all((share[0]>=.5)==(d.aligned_tier=='GREEN')) and np.all((share[0]<.2)==(d.aligned_tier=='RED'))
    for j,m in enumerate(M):
        np.testing.assert_allclose(rc[0,:,j],d['par_epi_'+m],atol=1e-9,rtol=0,equal_nan=True)
        np.testing.assert_allclose(bl[0,:,j],d['bleed_epi_'+m],atol=1e-9,rtol=0,equal_nan=True)
    def record(t,y):
        lo,hi=ci(y[1:]);return dict(**t,point=y[0],lo=lo,hi=hi,n_valid=int(np.isfinite(y[1:]).sum()))
    result=[];strata=[];loo=[];cor=[]
    for name,q in [('combined',d[d.cohort!='BRCA24']),*list(d.groupby('cohort'))]:
        sub=q[~q.control];ii=sub.index.to_numpy();mass=share[:,ii]
        ages=np.broadcast_to(sub.prior.to_numpy(),mass.shape)
        for m in ('bp_gibbs','bp_upd'):
            j=M.index(m)
            base=dict(scope=name,method=m,seed=seed)
            rr=rc[:,ii,j];bb=np.abs(bl[:,ii,j]);dd=rr-rc[:,ii,0]
            for nm,u in [('recovery',rr),('abs_residual',bb),('increment',dd)]:
                ok=np.isfinite(mass[0])&np.isfinite(u[0])
                vals=np.asarray([rho(a,b) for a,b in zip(mass[:1],u[:1])])
                cor.append(dict(**base,measure=nm,n=int(ok.sum()),rho=vals[0]))
            for grouping,gg,red in [('reassigned',mass>=.5,mass<.2),('fixed',mass[0:1]>=.5,mass[0:1]<.2),('prior',ages=='GREEN',ages=='RED')]:
                info={**base,'grouping':grouping}
                for tag,arr in [('recovery_G_R',rr),('gain_G_R',dd),('residual_R_G',bb)]:
                    with warnings.catch_warnings():
                        warnings.simplefilter('ignore')
                        G=np.nanmedian(np.where(gg,arr,np.nan),axis=1)
                        R=np.nanmedian(np.where(red,arr,np.nan),axis=1)
                    u=R-G if tag=='residual_R_G' else G-R
                    result.append(record({**info,'endpoint':tag,'n_green':int(gg[0].sum()),'n_red':int(red[0].sum())},u))
                if grouping=='reassigned':
                    for metric,y in [('n_green',gg.sum(axis=1)),('n_red',red.sum(axis=1)),('changed',((gg!=gg[:1])|(red!=red[:1])).sum(axis=1))]:
                        result.append(record({**info,'endpoint':metric},y))
            for field,zz in [('parent',strata),('study',loo)]:
                for value in sub[field].drop_duplicates():
                    a=sub[sub[field]==value] if field=='parent' else sub[sub[field]!=value]
                    ig=a[a.aligned_tier=='GREEN'].index.to_numpy();ir=a[a.aligned_tier=='RED'].index.to_numpy()
                    w=dict(**base,level=value,n_green=len(ig),n_red=len(ir))
                    if len(ig) and len(ir):
                        for tag,xx in [('recovery_G_R',rc[0,:,j]),('gain_G_R',rc[0,:,j]-rc[0,:,0]),('residual_R_G',-np.abs(bl[0,:,j]))]:
                            w[tag]=float(np.nanmedian(xx[ig])-np.nanmedian(xx[ir]))
                    zz.append(w)
    out=pd.DataFrame(result)
    check=pd.read_table(O/('BP_bootstrap_'+seed+'.tsv')).query("grouping=='aligned_tier'")
    match=out.query("grouping=='fixed'").merge(check,left_on=['scope','method','endpoint'],right_on=['scope','method','measure'],validate='1:1')
    assert len(match)==24
    for field in ['point','lo','hi']:np.testing.assert_allclose(match[field+'_x'],match[field+'_y'],rtol=0,atol=1e-10,equal_nan=True)
    save(out,'BP_reassign_'+seed);save(pd.DataFrame(strata),'BP_lineages_'+seed);save(pd.DataFrame(loo),'BP_leave_study_'+seed);save(pd.DataFrame(cor),'BP_covariation_'+seed)
    print(out.query("scope in ['combined','BRCA24'] and method=='bp_gibbs' and grouping=='reassigned'").round(4).to_string(index=False))
if __name__=='__main__':run(sys.argv[1])
