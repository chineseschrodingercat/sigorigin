"""External transport with fixed atlas and label construction, no hyperparameter fitting."""
from common import *
import itertools,sys
from sklearn.metrics import roc_auc_score
sys.path.insert(0,str(REPO/'tools/sigorigin'))
from sigorigin import ReferenceAtlas
from sigorigin.audit import _shapley_7,traffic_light_from_share
atlas=ReferenceAtlas()
frozen=meta[meta.named_parent!='Neutrophil'].copy()
assert len(frozen)==122
atlas_priors=tab('loco_with_bulk_fhat_and_medratio').pivot(index='signature',columns='held_out_cancer',values='true_pct_leads')
domains={'GSE149614':'HCC','GSE144735':'CRC','GSE131907':'NSCLC'}
def auc(y,x):
    y=np.asarray(y,dtype=bool)
    n=y.sum(axis=-1)
    return ((rankdata(x,axis=-1)*y).sum(axis=-1)-n*(n+1)/2)/(n*(y.shape[-1]-n))
def formula(r,f):
    return f*r/(1-f+f*r)
def calculate(tag):
    z=np.load(O/(tag+'_umi.npz'),allow_pickle=False)
    lin=z['lin'].tolist();g=pd.Index(z['genes']);donors=z['donors'];mat=z['mat']
    assert g.is_unique and lin==atlas.lineages
    domain=domains[tag]; exclusion=[domain] if domain in atlas.cancers else []
    print('START',tag,domain,'excluded',exclusion,flush=True)
    a=frozen.copy()
    a['prior']=atlas_priors.drop(columns=exclusion).median(axis=1)
    a['n_assayed']=[len(set(members[s])&set(g)) for s in a.index]
    a['coverage']=a.n_assayed/a.n_genes
    b=pd.DataFrame(mat.sum(axis=1).T,index=g,columns=donors)
    fr=mat.sum(axis=2)/mat.sum(axis=(1,2))[:,None]
    ests={'exact':dict(zip(lin,np.median(fr,axis=0)))}
    for m in ['median_ratio','nnls']:
        ests[m]=atlas.estimate_bulk_f(b,estimator=m,exclude_cancers=exclusion)['median_f_hat']
    save(pd.DataFrame(fr,index=donors,columns=lin).reset_index(names='patient'),tag+'_f')
    for m,f_est in ests.items():
        a['f_'+m]=a.named_parent.map(f_est)
        pred=pd.DataFrame([atlas.predict_eq1_share(members[s],a.loc[s,'named_parent'],a.loc[s,'f_'+m],exclude_cancers=exclusion) for s in a.index],index=a.index)
        a['pred_'+m]=pred['mol_share_hat']
        a['tier_'+m]=pred['traffic_light']
        a['R']=pred.R_ref
    save(a.reset_index(),tag+'_predictions_before_labels')
    print(tag,'predictions completed',len(a),flush=True)
    rows=[]
    for s,v in a.iterrows():
        ids=g.get_indexer(members[s]);ids=np.unique(ids[ids>=0]);k=lin.index(v.named_parent)
        for j,p in enumerate(donors):
            mol=mat[j][:,ids].sum(axis=1)
            if len(ids)<2 or mol.sum()<=0:
                rows.append(dict(signature=s,patient=p,problem='coverage_or_zero'));continue
            sh=_shapley_7(mat[j].astype(np.float64),ids)
            if not np.isfinite(sh).all():
                rows.append(dict(signature=s,patient=p,problem='nonfinite'));continue
            assert abs(sh.sum()-1)<1e-11
            win=sh.argmax()
            rows.append(dict(signature=s,patient=p,lead=float(win==k),winner=lin[win],parent_share=sh[k],molecular=mol[k]/mol.sum(),tie=(np.isclose(sh,sh.max(),atol=1e-12,rtol=0).sum()>1),problem=''))
    pp=pd.DataFrame(rows);save(pp,tag+'_leadership')
    mm=pp.pivot(index='signature',columns='patient',values='lead').reindex(index=a.index,columns=donors)
    a['n_eval']=mm.count(axis=1);a['lead_rate']=mm.mean(axis=1)
    a['median_molecular']=pp.groupby('signature').molecular.median()
    a['median_shapley']=pp.groupby('signature').parent_share.median()
    a['faithful']=(a.lead_rate>=.50).astype(float).mask(a.n_eval==0)
    assert a.loc[a.faithful.notna()].notna().all().all()
    save(a.reset_index(),tag+'_validation')
    print(tag,'n none',int(a.faithful.isna().sum()),'missing pairs',pp.problem.ne('').sum(),'tied',pp.tie.eq(True).sum(),flush=True)
    summary=[];tiers=[];cls=[]
    for subset,idx in [('eligible',a.n_eval>0),('coverage80', (a.coverage>=.8)&(a.n_eval>0)),('complete',a.n_eval==len(donors)),('no3CA',(a.n_eval>0)&~a.index.str.startswith('3CA_')),('no_parenchyma',(a.n_eval>0)&(a.named_parent!='epithelial')),('no_single_cell_derived',(a.n_eval>0)&~a.index.str.startswith(('3CA_','Chu2023_','Leader2021_','Kieffer2020_','Cheng2021_')))]:
        xx=a[idx]
        y=xx.faithful
        zrow=dict(tag=tag,cancer=domain,subset=subset,n_patients=len(donors),n=len(y),n_pos=int(y.sum()))
        for m in ['prior','pred_exact','pred_nnls','pred_median_ratio','R','f_exact']:
            zrow[m]=roc_auc_score(y,xx[m])
            assert np.allclose(auc(y,xx[m]),zrow[m],atol=1e-12)
        for m in ['exact','nnls','median_ratio']:
            for tier,d0 in xx.groupby('tier_'+m):
                tiers.append(dict(tag=tag,subset=subset,mode=m,tier=tier,n=len(d0),positive=int(d0.faithful.sum()),precision=d0.faithful.mean(),median_lead=d0.lead_rate.median()))
        for cl,d0 in xx.groupby('design_type'):
            cls.append(dict(tag=tag,subset=subset,design_type=cl,n=len(d0),median_lead=d0.lead_rate.median(),n_pos=int(d0.faithful.sum()),median_share=d0.median_molecular.median()))
        for cl,c in [(I,'id'),(H,'shared')]:
            zrow[c]=xx.loc[xx.design_type==cl,'lead_rate'].median()
        zrow['gap']=zrow['id']-zrow['shared']
        summary.append(zrow)
        if subset=='eligible':print(zrow)
    save(pd.DataFrame(summary),tag+'_overview');save(pd.DataFrame(tiers),tag+'_tiers');save(pd.DataFrame(cls),tag+'_classes')
    x=a[a.n_eval>0];obs=mm.loc[x.index].to_numpy().T;mi=x.named_parent.map(lin.index).to_numpy()
    print(pd.DataFrame(tiers).query('subset=="eligible" and mode=="exact"').to_string(index=False))
    # Keep a common set of evaluable signatures for split and bootstrap analyses.
    ok=np.isfinite(obs).all(axis=0)
    x=x.iloc[ok];obs=obs[:,ok];mi=mi[ok]
    t=np.arange(len(donors))
    def resample(ia,ib):
        f=np.median(fr[ia],axis=1)[:,mi]
        y=obs[ib].mean(axis=1)
        score=formula(x.R.to_numpy(),f)
        flags=y>=.50
        comp=auc(flags,score); prior=auc(flags,x.prior.to_numpy())
        idr=np.median(y[:,(x.design_type==I).to_numpy()],axis=1)
        shr=np.median(y[:,(x.design_type==H).to_numpy()],axis=1)
        results={'identity':idr,'shared':shr,'gap':idr-shr,'exact_auc':comp,'prior_auc':prior,'exact_minus_prior':comp-prior}
        for nm,mask in [('green',score>=.5),('red',score<.2)]:
            results[nm+'_faithful']=(mask&flags).sum(axis=1)/mask.sum(axis=1)
        return pd.DataFrame(results)
    rng=np.random.default_rng(20261211)
    draws=rng.integers(0,len(donors),(5000,len(donors)))
    bs=resample(draws,draws)
    summ=[]
    if len(t)<=14:
        left=np.array(list(itertools.combinations(t,len(t)//2)))
    else:
        left=np.array([rng.permutation(t)[:len(t)//2] for _ in range(1000)])
    right=np.array([np.setdiff1d(t,ii) for ii in left])
    sp=resample(left,right)
    for setname,df in [('patient_boot',bs),('disjoint_split',sp)]:
        for m in df.columns:
            summ.append(dict(tag=tag,sensitivity=setname,n_lists=len(x),measure=m,n=len(df),q025=df[m].quantile(.025),median=df[m].median(),q975=df[m].quantile(.975)))
    save(pd.DataFrame(summ),tag+'_resampling')
    print(tag,'resampled and split',len(x),len(sp),flush=True)
if __name__=='__main__':
    for tag in sys.argv[1:]:calculate(tag)
