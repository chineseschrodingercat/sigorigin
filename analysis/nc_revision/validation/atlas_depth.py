"""Fixed catalog, uniform panel/background/depth diagnostics. Numba with no fastmath."""
from rank_partition import *
import numba
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata
@numba.njit(cache=True)
def monotone(m,gflat,sub,parents,W,do_extra):
    G=m.shape[1]
    allcounts=m.sum(axis=0)
    depth=allcounts.sum()
    bins=np.bincount(allcounts)
    hf=2*np.cumsum(bins)-bins
    nr=len(parents)
    res=np.full((nr,19),np.nan)
    intW=np.rint(W*420.)
    for i in range(nr):
        ii=gflat[sub[i]:sub[i+1]]
        k=parents[i]
        K=len(ii)
        if K<2:continue
        full=np.sort(allcounts[ii])
        zero_count=bins[0]-np.sum(full==0)
        S=np.zeros(128);L=np.zeros(128);phi0=np.zeros(7)
        equal=np.zeros(7);proportions=np.zeros(7);xd=np.zeros(128,dtype=np.int64)
        mass=0.;dets=0;linpos=0
        for idx in ii:
            sm=allcounts[idx]
            if sm<=0:continue
            dets+=1;mass+=sm;u=0
            for j in range(7):
                if m[j,idx]>0:u+=1
                if do_extra:
                    equal[j]+=m[j,idx]/sm;proportions[j]+=m[j,idx]
            if do_extra:
                linpos+=u
                for j in range(7):
                    if m[j,idx]>0:phi0[j]+=zero_count/u
            for j in range(7):
                for c in range(1<<j):
                    xd[c+(1<<j)]=xd[c]+m[j,idx]
            for c in range(1,128):
                x=xd[c]
                if x==0:continue
                sub_rank=np.searchsorted(full,x,side='left')+np.searchsorted(full,x,side='right')
                S[c]+=hf[x]-sub_rank-zero_count
                if do_extra:L[c]+=np.log1p(x*1e6/depth)
        if mass==0 or S[127]==0.:continue
        exact=intW@S
        v=exact/(S[127]*420.)
        res[i,0]=v[k];res[i,1]=(v[k]>=v.max()-1e-12)
        res[i,2]=((np.abs(v-v.max())<1e-12).sum()>1)
        res[i,3]=(np.argmax(exact)==k)
        res[i,4]=(v[k]>.5+1e-12)
        res[i,5]=(m[k,ii].sum()/mass)
        res[i,6]=(res[i,5]>.5+1e-12)
        if not do_extra:continue
        P=(W@S)-phi0
        if P.sum()>1e-8:
            res[i,7]=P[k]/P.sum()
            res[i,8]=(np.argmax(P)==k)
        Q=W@L/L[127]
        res[i,9]=Q[k];res[i,10]=(np.argmax(Q)==k)
        res[i,11]=equal[k]/dets;res[i,12]=(np.argmax(equal)==k)
        res[i,13]=S[1<<k]/S[127];res[i,14]=S[127-(1<<k)]/S[127]
        res[i,15]=phi0.sum()/S[127];res[i,16]=linpos/dets
        res[i,17]=(np.argmax(proportions)==k);res[i,18]=dets/K
    return res
cols=['rank_parent','lead_if_tie','tied','lead','majority','molecular','mass_majority','positive_parent','positive_lead','log_parent','log_lead','gene_parent','gene_lead','alone','complement','zero_weight','mean_expressors','mass_lead','detected']
def panel(gi):
    arr=[]
    for s in meta.index:
        a=gi.get_indexer(members[s]);arr.append(np.unique(a[a>=0]))
    return np.concatenate(arr).astype('int64'),np.r_[0,np.cumsum(list(map(len,arr)))].astype('int64'),meta.named_parent.map(LIN.index).to_numpy('int64')
def full():
    ds=read_atlas(False);groups=patient_table().groupby('cohort').cancer.first().to_dict()
    common=pd.Index(sorted(set.intersection(*(set(g) for g,v in ds.values()))));assert len(common)==13584
    pats=[];masks=[];records=[]
    for co,(g,mm) in ds.items():
        ix=g.get_indexer(common)
        assert ix.min()>=0
        a=panel(g);b=panel(common)
        for p,m in sorted(mm.items()):
            m=np.ascontiguousarray(m,dtype='int64');w=np.ascontiguousarray(m[:,ix])
            pats.append((co,p,m,w,a,b))
            records.append(dict(cohort=co,patient=p,full=m.sum(),shared=w.sum(),features=len(g),common=len(ix)))
    df=pd.DataFrame(records);save(df,'depth_inputs')
    target=int(min(500000,(df.shared.min()//100000)*100000));assert target>0
    print('target',target,'min shared',df.shared.min(),flush=True)
    for gtype in ['original','common']:
        blocks=[]
        for i,(co,p,m,w,a,b) in enumerate(pats):
            counts=m if gtype=='original' else w
            tools=a if gtype=='original' else b
            val=monotone(counts,*tools,W7,True)
            for j in range(11):
                if j>0:
                    rg=np.random.default_rng(np.random.SeedSequence([20261211,i,j,0 if gtype=='original' else 1]))
                    thin=rg.multivariate_hypergeometric(counts.ravel(),target,method='marginals').reshape(counts.shape)
                    assert thin.sum()==target
                    val=monotone(thin,*tools,W7,False)
                y=pd.DataFrame(val[:,:7] if j else val,columns=cols[:7] if j else cols)
                blocks.append(y.assign(cohort=co,cancer=groups[co],patient=p,signature=meta.index,draw=j,depth=target if j else counts.sum(),background=gtype))
            if (i+1)%25==0:print(gtype,i+1,flush=True)
        z=pd.concat(blocks,ignore_index=True)
        if gtype=='original':
            x=patient_table()
            j=z[(z.draw==0)&z.lead.notna()].merge(x,on=['cohort','patient','signature'],validate='1:1')
            assert len(j)==len(x)
            print('agreement',len(j),'norm',np.max(abs(j.rank_parent-j.parent_score_share)),'mass',np.max(abs(j.molecular-j.parent_mol_share)),'wrong',(j.lead!=j.parent_leads).sum(),flush=True)
            assert np.allclose(j.rank_parent,j.parent_score_share,rtol=0,atol=1e-11) and (j.loc[j.tied==0,'lead']==j.loc[j.tied==0,'parent_leads']).all()
            jj=j[j.tied.eq(1)]
            save(jj[['cohort','patient','signature','named_parent','rank_parent','lead','lead_if_tie','parent_leads','leading_lineage']+[s for s in j if s.startswith('sh_')]],'depth_atlas_exact_ties')
            print('Verified all mismatches are exact ties',len(jj),'tied rows, preserve manuscript convention for these in baseline',flush=True)
            for u in jj.itertuples():
                z.loc[(z.draw==0)&z.cohort.eq(u.cohort)&z.patient.eq(u.patient)&z.signature.eq(u.signature),'lead']=int(u.parent_leads)
        for g in [z[z.draw==0],z[z.draw!=0].drop(columns=cols[7:])]:
            name=gtype+('_unthinned' if (g.draw==0).all() else '_fixed')
            g.to_csv(O/('depth_atlas_'+name+'.tsv.gz'),index=False,sep='\t',compression={'method':'gzip','compresslevel':2,'mtime':0})
def summarize():
    tr=tab('loco_with_bulk_fhat_and_medratio').rename(columns={'held_out_cancer':'cancer'})
    rec=[];ties=[];case=[];multi=[];typ=[]
    for bk,depth in itertools.product(['original','common'],['unthinned','fixed']):
        z=pd.read_table(O/('depth_atlas_'+bk+'_'+depth+'.tsv.gz'),dtype={'patient':str})
        for j,h in z.groupby('draw'):
            assert len(h)==20300
            info=dict(background=bk,depth=depth,draw=j)
            h=h.copy()
            h['eligible']=h.signature.map(meta.named_parent).ne('Neutrophil')|h.cohort.isin(gran)
            h['lead_excl_tie']=h.lead.mask(h.tied.eq(1))
            for key in ['positive','gene','log']:
                if key+'_parent' in h:h[key+'_majority']=h[key+'_parent'].gt(.5+1e-12).astype(float).mask(h[key+'_parent'].isna())
            use=['lead','majority','mass_majority','lead_excl_tie']+([i for i in ['positive_lead','positive_majority','log_lead','log_majority','gene_lead','gene_majority','mass_lead'] if i in h] if depth=='unthinned' else [])
            ties.append(dict(**info,total=len(h),finite=h.lead.notna().sum(),ties=h.tied.sum(),eligible=h.eligible.sum(),eval_eligible=h[h.eligible].lead.notna().sum()))
            s=h[h.eligible].groupby('signature')[use].mean().join(meta.design_type)
            for c,d in s.groupby('design_type'):
                for metric in use:
                    rec.append(dict(**info,category=c,metric=metric,n=d[metric].notna().sum(),median=d[metric].median()))
            for cc,a in h[h.eligible].groupby('cancer'):
                u=a.groupby('signature').lead.mean().groupby(meta.design_type).median()
                case.append(dict(**info,cancer=cc,identity=u[I],shared=u[H],delta=u[I]-u[H]))
            e=h.groupby(['signature','cancer'])[use].mean().reset_index().merge(tr,on=['signature','cancer'],validate='1:1')
            assert len(e)==1260
            for tier,ds in e.groupby('tl_exact'):
                for metric in use:
                    multi.append(dict(**info,tier=tier,metric=metric,n=len(ds),valid=ds[metric].notna().sum(),k=ds[metric].ge(.5).sum(),k_strict=ds[metric].gt(.5).sum()))
            if depth=='unthinned':
                tt=h.merge(tr[['signature','cancer','tl_exact']],on=['signature','cancer'],validate='m:1')
                for tier,ds in tt.groupby('tl_exact'):
                    cols_m=['rank_parent','molecular','positive_parent','log_parent','gene_parent','alone','complement','zero_weight','mean_expressors']
                    typ.append(dict(**info,tier=tier,**ds[cols_m].median().to_dict()))
    for rows,nm in [(ties,'flows'),(rec,'classes'),(case,'cancers'),(multi,'tiers'),(typ,'components')]:save(pd.DataFrame(rows),'depth_atlas_'+nm)
    a=pd.DataFrame(rec)
    print(a[a.category.isin([H,I])].groupby(['background','depth','category','metric'])['median'].median().unstack('metric').round(4).to_string())
    b=pd.DataFrame(multi)
    print(b[b.tier=='GREEN'].groupby(['background','depth','metric']).k.median().unstack('metric').to_string())
    print(pd.DataFrame(ties).groupby(['background','depth'])[['finite','ties','eval_eligible']].agg(['min','max']))
if __name__=='__main__':
    if '--summarize' not in sys.argv:full()
    summarize()
