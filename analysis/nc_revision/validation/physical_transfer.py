"""Transfer panel summaries to independent tissue domains and compare simple expression baselines."""
from atlas import *
from sorted_bridge import lung
def sources():
    a=read_atlas(False)
    b=patient_table()
    ro=[]
    assert LIN[2]=='epithelial'
    # Simple signed controls have no Shapley component, computed alongside every legitimate list.
    for co,(g,mm) in a.items():
        pats=sorted(mm.keys());x=np.stack([mm[p] for p in pats])
        E=x[:,2,:];N=x.sum(axis=1)-E;et=E.sum(1);nt=N.sum(1)
        for s in meta.index[meta.named_parent!='epithelial']:
            ii=g.get_indexer(members[s]);ii=np.unique(ii[ii>=0])
            if len(ii)<2:continue
            e=E[:,ii];n=N[:,ii]
            with np.errstate(all='ignore'):
                sh=e.sum(axis=1)/(e+n).sum(axis=1)
                r=e.sum(axis=1)/et-n.sum(axis=1)/nt
                dx=np.log2(1+e*1e6/et[:,None]).mean(axis=1)-np.log2(1+n*1e6/nt[:,None]).mean(axis=1)
            for i,p in enumerate(pats):ro.append(dict(cohort=co,patient=str(p),signature=s,share=sh[i],mass_contrast=r[i],log_contrast=dx[i]))
    j=b.assign(patient=b.patient.astype(str)).merge(pd.DataFrame(ro),on=['cohort','patient','signature'],validate='1:1',how='inner')
    assert len(j)==len(b[b.named_parent!='epithelial']) and j.share.notna().all()
    j['leading']=j.leading_lineage.eq('epithelial')
    j['origin']=j.sh_epithelial
    def report(h):
        c=h.groupby('signature')
        return pd.DataFrame({'leading':c.leading.mean(),'origin':c.origin.median(),'molecules':c.share.median(),'mass_contrast':c.mass_contrast.median(),'log_contrast':c.log_contrast.median(),'n_atlas':c.leading.size(),'n_contrast':c.log_contrast.count()})
    return report(j[j.cancer!='PDAC']),report(j[j.cancer!='NSCLC']),report(j)
def run():
    aa,ll,ff=sources()
    d=pd.read_table(O/'GSE143584_rank_signature.tsv').set_index('signature').loc[aa.index]
    np.testing.assert_allclose(aa.leading,d.nonPDAC_epi_rate,rtol=0,atol=1e-12)
    variables=['leading','origin','molecules','mass_contrast','log_contrast']
    t=pd.read_table(O/'TCGA_by_cancer.tsv')
    t=t[t.carcinoma& t.signature.isin(aa.index)]
    p=aa.copy().join(d[['named_parent','design_type','median_polarity','primary_study_unit']])
    p=p.rename(columns={'median_polarity':'LCM'})
    s=p.named_parent.eq('stroma')
    hair=(~p.index.str.startswith(('3CA_','Chu2023_','NeuMap_')))&p.design_type.ne('EcoTyper_state')
    assert s.sum()==35 and (~s).sum()==96 and hair.sum()==72
    res=[];new=[]
    def add(name,h,cols,label):
        w=h[cols+[label]].dropna()
        rec=dict(test=name,measure=label,n_panels=len(w),**{k:rho(w[k],w[label]) for k in cols})
        res.append(rec)
    for suffix,msk in [('all',np.ones(len(p),bool)),('stroma',s),('immune',~s),('no4',hair)]:
        add('pdac_'+suffix,p[msk],variables,'LCM')
    # Patient-level associations reported separately for each cancer then medians within each prespecified cancer set.
    groups=[('PAAD_only',t[t.cancer=='PAAD']),('12_new',t[~t.sc]),('22_all',t)]+list(t.groupby('cancer'))
    for nm,tg in groups:
        for measurement in ('pur','pur_zscore','meth_leuk'):
            val=tg.groupby('signature')[measurement].median().rename(measurement)
            y=p.join(val)
            ix=~s if measurement=='meth_leuk' else np.ones(len(s),bool)
            add(nm,y[ix],variables+['LCM'],measurement)
            if nm in ['PAAD_only','12_new','22_all']:
                if measurement!='meth_leuk':
                    add(nm+'_stroma',y[s],variables+['LCM'],measurement)
                    add(nm+'_immune',y[~s],variables+['LCM'],measurement)
                add(nm+'_no4',y[ix&hair],variables+['LCM'],measurement)
            new.append(dict(test=nm,method=measurement,S05=val[f5],S03=val[f3],NeutIFN=val['NeutIFN-15']))
    save(pd.DataFrame(new),'TCGA_named_examples')
    save(p.reset_index(),'physical_panel_predictors')
    # Paired differences computed after technical rerun averaging.
    gr=lung()[0]['rank'];u=ll.join(p[['LCM','named_parent','design_type']])
    u['Ep_minus_CD10']=(gr['Ep']-gr['CD10']).median()
    u['Ep_minus_CD45']=(gr['Ep']-gr['CD45']).median()
    u['tissue_specific']=np.where(u.named_parent=='stroma',u.Ep_minus_CD10,u.Ep_minus_CD45)
    for r,label in [('stroma','Ep_minus_CD10'),('immune','Ep_minus_CD45'),('all','tissue_specific')]:
        sl=u.named_parent.eq('stroma') if r=='stroma' else u.named_parent.ne('stroma') if r=='immune' else np.ones(len(u),bool)
        add('lung_'+r,u[sl],variables+['LCM'],label)
    save(u.reset_index(),'physical_lung_by_panel')
    v=pd.read_table(O/'GSE184398_rank_bylist.tsv',index_col=0)
    w=ff.join(p[['LCM','named_parent','design_type']]).join((-v.median_paired).rename('tumor_minus_immune'))
    add('pan_cancer_eligible',w,variables+['LCM'],'tumor_minus_immune')
    save(w.dropna().reset_index(),'physical_pancancer_by_panel')
    df=pd.DataFrame(res);save(df,'physical_validation')
    print(df[~df.test.isin(t.cancer)].round(3).to_string(index=False))
    for metric in ['pur','pur_zscore','meth_leuk']:
        q=df[df.test.isin(t.cancer)&df.measure.eq(metric)]
        print(metric,len(q),(q.LCM>0).sum(),q.LCM.min(),q.LCM.max(),(q.leading>0).sum())
    print(pd.DataFrame(new).iloc[:9].round(4).to_string(index=False))
if __name__=='__main__':run()
