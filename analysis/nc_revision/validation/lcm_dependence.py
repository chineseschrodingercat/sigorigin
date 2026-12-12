"""Study-block and patient resampling, paired primary tumor contrasts. No re-use of PDAC single-cell truth."""
from common import *
from lcm import pair_delta
from scipy.stats import rankdata
def pcor(x,y,cov):
    cov=np.column_stack([np.ones(len(cov)),cov])
    ranks=rankdata(np.column_stack([x,y]),axis=0)
    e=ranks-cov@np.linalg.lstsq(cov,ranks,rcond=None)[0]
    return np.corrcoef(e.T)[0,1]
def analysis(tag):
    x=pd.read_table(O/(tag+'_rank_signature.tsv')).set_index('signature').loc[meta.index]
    sidx=x.index[x.named_parent!='epithelial'];x=x.loc[sidx]
    a=pd.read_table(O/(tag+'_rank_patient.tsv')).set_index('patient_id')[sidx]
    v=patient_table();v=v[(v.cancer!='PDAC')&v.signature.isin(sidx)].copy();v['epi']=v.leading_lineage.eq('epithelial').astype(float)
    e=v.pivot(index=['cohort','patient'],columns='signature',values='epi')[sidx]
    assert e.shape==(129,131)
    np.testing.assert_allclose(e.mean(),x.nonPDAC_epi_rate,atol=1e-12)
    np.testing.assert_allclose(a.median(),x.median_polarity,atol=1e-12)
    dkeys=[t.index.to_numpy() for _,t in e.reset_index().groupby('cohort')]
    studies=[h.index.to_numpy() for _,h in x.reset_index().groupby('primary_study_unit')]
    rng=np.random.default_rng(20261211)
    e1=e.to_numpy();e0=e.mean().to_numpy();a1=a.to_numpy();a0=a.median().to_numpy()
    base=rho(e0,a0);rec=[]
    def cor(q,b):
        yy=rankdata(np.stack([q,b]),axis=1)
        return np.corrcoef(yy)[0,1]
    for j in range(2000):
        idx=np.concatenate([rng.choice(t,len(t)) for t in dkeys])
        y=np.nanmean(e1[idx],axis=0)
        perms=rng.integers(0,len(a),len(a));t=np.median(a1[perms],axis=0)
        sel=np.concatenate([studies[j] for j in rng.integers(0,len(studies),len(studies))])
        rec.append([cor(e0[sel],a0[sel]),cor(y,t),cor(y[sel],t[sel])])
    rr=[]
    for k,vals in zip(['publication_blocks','atlas_and_lcm_donors','donors_and_publications'],np.array(rec).T):
        rr.append(dict(tag=tag,measure=k,donor_n=len(e1),lcm_n=len(a1),programs=len(x),blocks=len(studies),observed=base,nfinite=np.isfinite(vals).sum(),median=np.nanmedian(vals),lo=ci(vals)[0],hi=ci(vals)[1]))
    keep=~sidx.str.startswith(('3CA_','Chu2023_','NeuMap_'))
    ec=x.design_type.ne('EcoTyper_state')
    extra=[]
    kcov=pd.get_dummies(x[['named_parent','design_type']],drop_first=True,dtype=float).assign(size=np.log(x.n_genes),coverage=x.n_assayed/x.n_genes)
    for title,m in [('all',np.ones(len(x),bool)),('no_composites',x.design_type!='Composite_clinical'),('no_EcoTyper',ec),('no3major',keep),('no4major',keep&ec),('without_neut',x.named_parent!='Neutrophil')]+[(lab,x.named_parent==lab) for lab in x.named_parent.unique()]+[(lab,x.design_type==lab) for lab in x.design_type.unique()]:
        if m.sum()<5:continue
        h=x.loc[m]
        extra.append(dict(tag=tag,subset=title,n=len(h),rho=rho(h.nonPDAC_epi_rate,h.median_polarity),partial_rho=pcor(h.nonPDAC_epi_rate,h.median_polarity,kcov.loc[m].to_numpy()) if len(h)>=20 else np.nan))
    y=v[v.named_parent.ne('Neutrophil')|v.cancer.isin(['CRC','NSCLC','HNSCC'])]
    t=y.groupby('signature').epi.mean().reindex(sidx)
    extra.append(dict(tag=tag,subset='using_neutrophil_eligible_only',n=len(t),rho=rho(t,x.median_polarity)))
    inc=pd.read_table(O/(tag+'_included.tsv')).set_index('title')
    count=pd.read_table(next((D/tag).glob('*Counts*gz')),index_col=0,keep_default_na=False).groupby(level=0,sort=False).sum()
    rank=count[inc.index].rank(pct=True)
    eugenes=set(sum([members[s] for s in meta.index[meta.named_parent=='epithelial']],[]))
    gg=[]
    for label,omit in [('unmodified',set()),('without_named_epithelial_lists',eugenes),('without_highlights',{'OVOL2','ERBB3'})]:
        for s in [f5,f3]:
            k=[i for i in members[s] if i in rank.index and i not in omit]
            dt=pair_delta(rank.loc[k].T,inc)
            mu=dt.median()
            gg.append(dict(tag=tag,subset=label,signature=s,n_genes=len(k),n_gene_epi_higher=(mu>1e-12).sum(),n_gene_stroma_higher=(mu< -1e-12).sum(),**stats(dt.mean(axis=1))))
    return [pd.DataFrame(g) for g in [rr,extra,gg]]
if __name__=='__main__':
    g1=analysis('GSE143584');g2=analysis('GSE93326')
    for k,a,b in zip(['LCM_block_uncertainty','LCM_program_subsets','LCM_gene_removal'],g1,g2):
        save(pd.concat([a,b]),k)
        print(a.round(4).to_string(index=False))
