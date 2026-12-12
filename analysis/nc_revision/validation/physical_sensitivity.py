"""Within-sample alternatives and external score uncertainty at the patient and study levels."""
from atlas import *
from sorted_bridge import lung,ucsf
from scipy.stats import rankdata
def panel_classes():
    df=meta[meta.named_parent.ne('epithelial')].copy()
    assert len(df)==131
    return df
def singlecells():
    panels=panel_classes()
    p=patient_table()
    a=read_atlas(False)
    rr=[]
    for co,(g,mm) in a.items():
        ids=sorted(mm)
        z=np.stack([mm[y] for y in ids])
        ep=z[:,2,:];ne=z.sum(axis=1)-ep
        tot1=ep.sum(axis=1);tot2=ne.sum(axis=1)
        e=rankdata(ep,axis=1)/len(g);n=rankdata(ne,axis=1)/len(g)
        for s in panels.index:
            ix=g.get_indexer(members[s]);ix=np.unique(ix[ix>=0])
            if len(ix)<2:continue
            x=ep[:,ix];y=ne[:,ix]
            ok=(tot1>0)&(tot2>0)&((x+y).sum(1)>0)
            for i in np.flatnonzero(ok):
                rr.append(dict(cohort=co,patient=ids[i],signature=s,paired_rank=(e[i,ix]-n[i,ix]).mean(),prop=x[i].sum()/(x[i].sum()+y[i].sum()),logCPM=(np.log2(1+1e6*x[i]/tot1[i])-np.log2(1+1e6*y[i]/tot2[i])).mean(),cpm=(1e6*x[i]/tot1[i]-1e6*y[i]/tot2[i]).mean()))
    v=p[p.signature.isin(panels.index)].copy();v.patient=v.patient.astype(str)
    v['leading']=v.leading_lineage.eq('epithelial').astype(float)
    joined=v.merge(pd.DataFrame(rr),on=['cohort','patient','signature'],validate='1:1',how='left')
    assert len(joined)==len(v)
    return joined
def between(a,b):
    u=rankdata(a,axis=1);v=rankdata(b,axis=1)
    u-=u.mean(1)[:,None];v-=v.mean(1)[:,None]
    return (u*v).sum(1)/np.sqrt((u*u).sum(1)*(v*v).sum(1))
def boot(cohort,x,z,ph,who,B=2000):
    # patient resampling within each study cohort and across paired subjects. Resample entire ownership blocks of gene lists independently.
    q=panel_classes().loc[who]
    w=x[who].to_numpy();c=z[who].to_numpy()
    assert np.isfinite(c).all()
    study=[u.index.to_numpy() for _,u in q.reset_index(drop=True).groupby('primary_study_unit')]
    rows=[];base=rho(np.nanmean(w,axis=0),np.median(c,axis=0))
    a=[t.index.to_numpy() for _,t in x.reset_index().groupby('cohort')]
    b=[t.index.to_numpy() for _,t in pd.DataFrame({'ph':ph}).groupby('ph')]
    rng=np.random.default_rng(20261211)
    n=0;val=[]
    for _ in range(B//100):
        sid=np.concatenate([rng.choice(t,size=(100,len(t))) for t in a],axis=1)
        eid=np.concatenate([rng.choice(t,size=(100,len(t))) for t in b],axis=1)
        uy=np.nanmean(w[sid,:],axis=1);vy=np.median(c[eid,:],axis=1)
        val.extend(between(uy,vy))
        for id0 in range(100):
            idx=np.concatenate([study[i] for i in rng.integers(0,len(study),len(study))])
            rows.append(np.corrcoef(rankdata(uy[id0,idx]),rankdata(vy[id0,idx]))[0,1])
    r=[]
    for mode,y in [('patients',val),('patients_and_studies',rows)]:
        lo,hi=ci(y)
        r.append(dict(dataset=cohort,method=mode,n_panels=len(q),blocks=len(study),n_atlas=len(w),n_pairs=len(c),rho=base,n_valid=int(np.isfinite(y).sum()),med=np.nanmedian(y),lo=lo,hi=hi))
    return r
def run():
    panel=panel_classes()
    j=singlecells()
    u=lung()[0];pc=ucsf()[0]
    df=panel.index;sto=panel.named_parent.eq('stroma')
    pa=pd.read_table(O/'GSE143584_rank_patient.tsv',index_col='patient_id')[df]
    gl=u['rank'];tg=gl['CD45'][df].copy()
    tg.loc[:,sto]=gl['CD10'].loc[:,sto.index[sto]]
    lu=gl['Ep'][df]-tg
    def lung_alt(d,new):
        k=d['CD45'][df].copy()
        k.loc[:,sto]=new.loc[:,sto.index[sto]]
        return d['Ep'][df]-k
    plus=lung_alt(gl,(gl['CD10']+gl['CD31'])/2)
    c31=lung_alt(gl,gl['CD31'])
    loglung=lung_alt(u['log'],u['log']['CD10'])
    assert len(lu)==26 and not lu.isna().any().any()
    known=pd.read_table(O/'physical_lung_by_panel.tsv',index_col=0)
    np.testing.assert_allclose(lu.median().reindex(known.index),known.tissue_specific,atol=1e-12)
    pv=-pd.read_table(O/'GSE184398_rank_target_epi.tsv',index_col=0)
    ok=pc['rank'];pi=pv.index
    v=panel.loc[pv.columns];mf=v.named_parent.eq('myeloid')
    imm=((ok['Tcell']+ok['Treg'])/2)[pv.columns].copy()
    imm.loc[:,mf]=ok['Myeloid'].loc[:,mf.index[mf]]
    np.testing.assert_allclose((ok['tumor_epcam'][pv.columns]-imm).loc[pi],pv,rtol=0,atol=1e-12)
    grp=pi.str.replace(r'\d+$','',regex=True)
    re=[];bb=[];nums=[];leave=[]
    for key,a,b,gh in [('lung',j[j.cancer!='NSCLC'],lu,['LUNG']*len(lu)),('pdac',j[j.cancer!='PDAC'],pa,['PDAC']*len(pa)),('pan',j,pv,grp)]:
        a=a[a.signature.isin(b.columns)].copy()
        x=a.pivot(index=['cohort','patient'],columns='signature',values='leading').reindex(columns=b.columns)
        ss=panel.loc[b.columns]
        sp=ss.named_parent=='stroma'
        hair=(~ss.index.str.startswith(('3CA_','Chu2023_','NeuMap_')))&ss.design_type.ne('EcoTyper_state')
        h=a.dropna(subset=['paired_rank']).groupby('signature')
        pred=h[['prop','paired_rank','logCPM','cpm','sh_epithelial']].median().join(h.leading.mean()).rename(columns={'leading':'leading_measured'})
        pred['leading_full']=x.mean()
        pred['n_with_compartments']=h.size()
        truth=b.median()
        pred['paired_score']=truth
        pred['n_all']=x.count()
        nums.append(pred.reset_index().assign(dataset=key))
        for lab,idx in [('all',ss.index),('immune',ss.index[~sp]),('stroma',ss.index[sp]),('no4',ss.index[hair]),('non_neut',ss.index[ss.named_parent!='Neutrophil'])]+[(tr,sub.index) for tr,sub in ss.groupby('named_parent') if tr!='stroma']:
            if len(idx)<5:continue
            rr=dict(dataset=key,subset=lab,n=len(idx))
            for m in ['leading_full','leading_measured','sh_epithelial','prop','paired_rank','logCPM','cpm']:
                rr[m]=rho(pred.loc[idx,m],truth.loc[idx])
            re.append(rr)
            if lab=='all' or (key=='lung' and lab in ['stroma','immune']):
                bb.extend(boot(key+'_'+lab,x,b,gh,idx))
        def sens(name,t):
            pairs=t.median()
            leave.append(dict(dataset=key,condition=name,n_pairs=len(t),n_lists=len(pairs),rho=rho(x[pairs.index].mean(),pairs)))
        if key=='lung':
            for name,t in [('CD31_in_stroma',c31),('CD10_CD31_in_stroma',plus),('both_log',loglung),('all_CD45',gl['Ep'][df]-gl['CD45'][df]),('all_CD10',gl['Ep'][df]-gl['CD10'][df]),('all_CD31',gl['Ep'][df]-gl['CD31'][df]),('all_mean',gl['Ep'][df]-(gl['CD10'][df]+gl['CD45'][df]+gl['CD31'][df])/3)]:
                sens(name,t)
        if key=='pan':
            for site in sorted(set(grp)):sens('omit_'+site,b[grp!=site])
        for label,g in ss.groupby('primary_study_unit'):
            sens('remove_source__'+label,b.drop(columns=g.index))
    for name,z in [('physical_rank_controls',pd.DataFrame(re)),('physical_block_uncertainty',pd.DataFrame(bb)),('physical_source_controls',pd.DataFrame(leave)),('physical_signature_inputs',pd.concat(nums))]:
        save(z,name)
        if name in ['physical_rank_controls','physical_block_uncertainty']:print(z.round(4).to_string(index=False))
        if name=='physical_source_controls':
            print(z[~z.condition.str.startswith('remove')].round(4).to_string(index=False));print(z[z.condition.str.startswith('remove')].groupby('dataset').rho.agg(['min','max']))
if __name__=='__main__':run()
