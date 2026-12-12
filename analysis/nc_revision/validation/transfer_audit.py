"""Additional cohort endpoints and matched-coverage checks."""
from rank_partition import *
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata
TAGS=['GSE149614','GSE144735','GSE131907','PCa24']
def calc(label,g,m,pat,sigs):
    sums=m.sum(1);rks=rankdata(sums,axis=1)/len(g);out=[]
    for s in sigs:
        ii=g.get_indexer(members[s]);ii=np.unique(ii[ii>=0])
        if len(ii)<2:continue
        y=m[:,:,ii];bg=np.sort(np.delete(sums,ii,axis=1),axis=1)
        v=np.stack([values(b,u) for b,u in zip(bg,A7@y)])
        phi=v@W7.T;inc=v[:,-1]-v[:,0]
        assert np.allclose(v[:,-1],rks[:,ii].mean(1),atol=1e-12,rtol=0)
        assert np.max(abs(phi.sum(1)-inc))<1e-12
        k=LIN.index(meta.loc[s,'named_parent'])
        for j,p in enumerate(pat):
            mass=y[j].sum(1)
            if mass.sum()==0 or inc[j]<1e-12:continue
            sh=phi[j]/inc[j];mt=mass/mass.sum()
            src=int(sh.argmax());runner=np.max(np.delete(sh,k))
            out.append(dict(cohort=label,patient=str(p),signature=s,observed=LIN[src],top=sh.max(),parent=sh[k],rna=mt[k],top_rna=mt.max(),rna_leader=LIN[mt.argmax()],lead=src==k,tied=np.isclose(sh.max(),sh,atol=1e-12,rtol=0).sum()>1,margin=sh[k]-runner,topdiff=sh.max()-np.sort(sh)[-2]))
    return pd.DataFrame(out)
def prior_perf(s,y,k,reverse=False):
    if k==0:return 0.
    if reverse:s=-s
    cut=np.sort(s)[-k]
    return float(y[s>cut].sum()+y[s==cut].mean()*(k-int((s>cut).sum())))
def validate():
    v=[];tiers=[];all_rows=[];sets=[];checks=[]
    keys=['cohort','patient','signature']
    for tag in TAGS:
        a=np.load(O/(tag+'_umi.npz'));m=a['mat'];g=pd.Index(a['genes'])
        z=pd.read_table(O/(tag+'_validation.tsv')).set_index('signature')
        gt=pd.read_table(O/(tag+'_leadership.tsv'),dtype={'patient':str}).assign(cohort=tag)
        d=calc(tag,g,m,a['donors'],z.index);v.append(d)
        j=d.merge(gt,on=keys,validate='1:1')
        assert len(j)==len(d)==len(gt)==len(z)*len(m)
        assert j.observed.eq(j.winner).all() and j.lead_x.eq(j.lead_y).all()
        err=max(abs(j.parent-j.parent_share).max(),abs(j.rna-j.molecular).max())
        assert err<1e-11
        checks.append(dict(tag=tag,rows=len(j),max_error=err,n_tied=int(d.tied.sum()),n_close=int((d.topdiff<.05).sum()),n_missed=0))
        df=d.assign(rankmaj=d.parent>.5+1e-12,rnamaj=d.rna>.5+1e-12,m5=d.margin>=.05,m10=d.margin>=.1)
        yy=df.groupby('signature')[['lead','rankmaj','rnamaj','m5','m10']].mean().reindex(z.index)
        np.testing.assert_allclose(yy.lead,z.lead_rate,atol=1e-12)
        zz=yy.ge(.5).astype(int)
        zz['strict_donors']=yy.lead.gt(.5).astype(int)
        all_rows.append(pd.concat([z[['named_parent','design_type','lead_rate','n_eval','tier_exact','tier_nnls','tier_median_ratio','coverage','prior','pred_exact']],yy.drop(columns='lead').add_prefix('frac_'),zz.add_prefix('hit_')],axis=1).reset_index().assign(cohort=tag))
        for subset,mask in [('all',np.ones(len(z),bool)),('no_composites',z.design_type.ne('Composite_clinical')),('high_coverage',z.coverage>=.80),('no3CA',~z.index.str.startswith('3CA_')),('shared',z.design_type==H),('identity',z.design_type==I),('without_3CA_Chu_NeuMap',~z.index.str.startswith(('3CA_','Chu2023_','NeuMap_'))),('conservative',~z.index.str.startswith(('3CA_','Chu2023_','NeuMap_','Patil','Leader2021','Cheng2021','Kieffer','Zhang','Veglia','Bolli')) & z.design_type.ne('Composite_clinical'))]:
            sub=z[mask];t=zz.loc[sub.index]
            p=t.lead
            def auc(x):return roc_auc_score(p,x) if p.nunique()==2 else np.nan
            sets.append(dict(cohort=tag,subset=subset,n=len(sub),patients=len(m),positive=p.sum(),id_n=sum(sub.design_type==I),shared_n=sum(sub.design_type==H),id_med=sub.loc[sub.design_type==I,'lead_rate'].median(),shared_med=sub.loc[sub.design_type==H,'lead_rate'].median(),exact=auc(sub.pred_exact),prior=auc(sub.prior),nnls=auc(sub.pred_nnls),median_ratio=auc(sub.pred_median_ratio)))
            for mode in ['exact','median_ratio','nnls']:
                for lev in ['GREEN','AMBER','RED']:
                    use=sub['tier_'+mode].eq(lev);nn=int(use.sum())
                    if not nn:continue
                    r=dict(cohort=tag,subset=subset,method=mode,tier=lev,members=len(sub),k=nn)
                    for name in t:
                        actual=int(t.loc[use,name].sum())
                        r[name]=actual
                        if lev!='AMBER':
                            expected=prior_perf(sub.prior,t[name],nn,lev=='RED')
                            r[name+'_prior']=expected
                    tiers.append(r)
    save(pd.concat(v),'four_reevaluated')
    save(pd.DataFrame(checks),'four_accuracy_checks')
    save(pd.concat(all_rows),'four_endpoints')
    save(pd.DataFrame(sets),'four_sensitivity')
    x=pd.DataFrame(tiers)
    save(x,'four_tier_prior')
    ss=x.query("subset=='all' and method=='exact'")[['cohort','tier','k','lead','lead_prior','rankmaj','rankmaj_prior','rnamaj','m5','m10','strict_donors']]
    print(ss.round(3).to_string(index=False))
    print(ss.drop(columns='cohort').groupby('tier').sum().round(3).to_string())
    print(pd.DataFrame(checks))
    P=patient_table()
    missing=P[P.leading_score_share.isna()|P.mol_leader_share.isna()|P.mol_leader.isna()]
    print('unreported supplementary fields',len(missing),missing.cohort.unique())
    if missing.empty:return
    raw=read_atlas(False)
    filled=[]
    for co,h in missing.groupby('cohort'):
        g,mm=raw[co]
        y=calc(co,g,np.stack(list(mm.values())),list(mm),meta.index)
        j=h.merge(y,on=keys,validate='1:1')
        assert len(j)==len(h) and (j.observed==j.leading_lineage).all()
        np.testing.assert_allclose(j.parent,j.parent_score_share,rtol=0,atol=1e-10)
        np.testing.assert_allclose(j.rna,j.parent_mol_share,rtol=0,atol=1e-10)
        filled.append(j[keys+['leading_score_share','mol_leader','mol_leader_share','top','top_rna','rna_leader']])
    save(pd.concat(filled),'supplementary_fields_review')
if __name__=='__main__':validate()
