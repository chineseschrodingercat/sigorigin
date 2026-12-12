"""Validate the controlled-pair source scores, alternative modules, independent cohorts."""
from programs import *
from scipy.stats import wilcoxon, mannwhitneyu
import hashlib
ANCHOR=assignments('pruning_04b_pruning_tcga_crosspat.py','ANCHOR_MAP')
SEEDS=assignments('derivation_02_controlled_derivation_r1m2.py','SEEDS')
gran={'CRC','NSCLC','PDAC','HNSCC'}
EXT=['GSE149614','GSE144735','GSE131907']
def part(x,y,z,n=5):
    x,y,z=map(np.asarray,[x,y,z]);f=np.isfinite(x)&np.isfinite(y)&np.isfinite(z)
    if f.sum()<n:return np.nan
    rx,ry,rz=rankdata(x[f]),rankdata(y[f]),rankdata(z[f])
    if np.ptp(rx)<1e-12 or np.ptp(ry)<1e-12:return np.nan
    if np.ptp(rz)<1e-12:return np.corrcoef(rx,ry)[0,1]
    a=rx-np.polyval(np.polyfit(rz,rx,1),rz)
    b=ry-np.polyval(np.polyfit(rz,ry,1),rz)
    if np.std(a)<1e-12 or np.std(b)<1e-12:return np.nan
    return float(np.corrcoef(a,b)[0,1])
def by_disease(full,ext=True):
    names=patient_table().groupby('cohort').cancer.first().to_dict()
    cancer={}
    for co,(g,mm) in full.items():
        if not ext and co in EXT:continue
        key=names.get(co,co)
        for donor,m in mm.items():
            total=m.sum(axis=1)
            rk={li:rankdata(m[li])/len(g) for li in range(7) if total[li]>=500}
            cancer.setdefault(key,[]).append((co,donor,g,m,total,rk))
    return cancer
def point(gi,r,gl,n=2):
    ix=gi.get_indexer(gl);ix=ix[ix>=0]
    return r[ix].mean() if len(ix)>=n else np.nan
def lead(ix,m,li):
    if len(ix)<2 or m[:,ix].sum()==0:return np.nan
    sh=_shapley_7(m,ix)
    return float(np.argmax(sh)==li) if np.isfinite(sh).all() else np.nan
from sigorigin.audit import _shapley_7
def modules():
    # Recover the external gene universe from archived pair-specific sets. Each
    # current pair then excludes its two lists and defining seeds, as in discovery.
    if os.environ.get('SIGORIGIN_GMT')=='1':return from_gmt()
    table=pd.read_table(SOURCE/'validation/controlled_state_modules.tsv')
    table=table[table.kind=='external']
    return {k:sorted({g for row in d.genes for g in row.split(';')}) for k,d in table.groupby('source')}
def from_gmt():
    files=[ROOT/'data/original_inputs/phase0/clinical/inputs/h.all.v2025.1.Hs.symbols.gmt',D/'c2.cp.reactome.v2025.1.Hs.symbols.gmt']
    save(pd.DataFrame([dict(file=f.name,sha256=hashlib.sha256(f.read_bytes()).hexdigest()) for f in files]),'module_inputs')
    return {z[0]:z[2:] for f in files for z in [s.split('\t') for s in f.read_text(encoding='utf8').splitlines()]}
def compute():
    mod=modules();defn=tab('r1m2_derived_paired_signatures')
    goals=tab('r1m2_controlled_derivation_heldout')
    C=by_disease(inputs());rows=[];sm=[];rec=[]
    for i,r in defn.iterrows():
        w=r.within_genes.split(';');cr=r.cross_genes.split(';')
        ranking=r.ref_state_top100.split(';');excl=set(w+cr)
        refs={'orig':[g for g in ranking if g not in excl][:40]}
        family='subtype'
        if r.state_class=='Shared_pathway_state':
            family=r.state_name if r.state_name in SEEDS else 'Cycling'
            external={'Cycling':'HALLMARK_G2M_CHECKPOINT','Stress_HSP':'REACTOME_HSF1_DEPENDENT_TRANSACTIVATION','IFN':'HALLMARK_INTERFERON_ALPHA_RESPONSE'}[family]
            others=set(mod[external])-excl-set(SEEDS.get(family,[]))
            refs['external']=sorted(others);refs['strict']=sorted(others-set(ranking))
        for label,genes in refs.items():
            assert not (set(genes)&excl)
            rec.append(dict(pair=i,kind=label,n_genes=len(genes),source='discovery40' if label=='orig' else external,n_overlap=len(set(genes)&excl),genes=';'.join(genes)))
        par=r.parent_lineage;li=LIN.index(par);ag=members[ANCHOR[par]]
        select=[k for k in C if k!=r.discovery_cancer and (par!='Neutrophil' or k in gran) and not (k=='GSE131907' and r.discovery_cancer=='NSCLC')]
        info=dict(pair=i,discovery=r.discovery_cancer,parent=par,state=r.state_name,state_class=r.state_class,definition=r.state_definition,family=family)
        for c in select:
            vals=[];leaders=[];cov=[]
            for co,p,g,m,tot,rk in C[c]:
                l=[]
                for gl in (w,cr):
                    ix=g.get_indexer(gl);ix=ix[ix>=0]
                    l.append(lead(ix,m,li))
                leaders.append(l)
                if li not in rk:continue
                vals.append([point(g,rk[li],gl) for gl in (w,cr,ag)]+[point(g,rk[li],gl,2 if k=='orig' else 5) for k,gl in refs.items()])
                cov.append([len(g.intersection(gl)) for gl in refs.values()])
            rr=dict(**info,source='new' if c in EXT else 'atlas',cancer=c,patients=len(C[c]),n_correl=len(vals))
            for j,name in enumerate(('within','cross')):
                leadv=np.array(leaders)[:,j]
                rr[name+'_n']=np.isfinite(leadv).sum();rr[name+'_wins']=np.nansum(leadv)
                for l,k in enumerate(refs):
                    arr=np.array(vals)
                    rr[k+'_'+name]=part(arr[:,j],arr[:,l+3],arr[:,2]) if len(vals)>=5 else np.nan
                    rr[k+'_n_genes_min']=np.min(np.array(cov)[:,l]) if cov else np.nan
            rows.append(rr)
        if not select:continue
        for source,h in pd.DataFrame([q for q in rows if q['pair']==i]).groupby('source'):
            v=dict(**info,source=source,n_cancers=len(h),n_total=h.patients.sum())
            for name in ('within','cross'):
                v[name+'_n']=h[name+'_n'].sum()
                v[name+'_lead']=h[name+'_wins'].sum()/h[name+'_n'].sum()
            v['gain']=v['cross_lead']-v['within_lead']
            for k in refs:
                ok=h[[k+'_within',k+'_cross']].notna().all(axis=1);v[k+'_k']=ok.sum()
                for name in ('within','cross'):
                    v[k+'_'+name]=h.loc[ok,k+'_'+name].median()
                v[k+'_delta']=v[k+'_cross']-v[k+'_within']
            if source=='atlas':
                for name in ['within','cross']:
                    assert np.isclose(v[name+'_lead']*100,goals.loc[i,'held_leads_'+name],atol=1e-9),(i,name,v,goals.loc[i])
                    assert np.isclose(v['orig_'+name],goals.loc[i,'held_state_prho_'+name],atol=1e-8),(i,name,v['orig_'+name],goals.loc[i,'held_state_prho_'+name])
            sm.append(v)
    save(pd.DataFrame(rows),'controlled_state_bycancer');save(pd.DataFrame(rec),'controlled_state_modules')
    df=pd.DataFrame(sm);save(df,'controlled_state_byset')
    return df
def summary(df):
 out=[]
 for source,x in df.groupby('source'):
    for title,h in [('all',x),('subtype',x[x.family=='subtype']),('shared',x[x.family!='subtype']),('seeds',x[x.definition!='author_subtype']),('cycling',x[x.family=='Cycling']),('IFN',x[x.family=='IFN']),('stress',x[x.family=='Stress_HSP']),('BRCA_shared',x[(x.discovery=='Breast')&(x.family!='subtype')]),('NSCLC_shared',x[(x.discovery=='NSCLC')&(x.family!='subtype')])]:
        if h.empty:continue
        for end in ['lead','orig','external','strict']:
            c1,c2=('within_lead','cross_lead') if end=='lead' else (end+'_within',end+'_cross')
            d=h.dropna(subset=[c1,c2]);delta=d[c2]-d[c1]
            if len(d)==0:continue
            out.append(dict(source=source,group=title,endpoint=end,n=len(d),within=d[c1].median(),cross=d[c2].median(),delta=delta.median(),increase=(delta>1e-9).sum(),decrease=(delta< -1e-9).sum(),ties=(abs(delta)<=1e-9).sum(),signed_rank_p=wilcoxon(delta).pvalue if (abs(delta)>1e-9).any() and len(d)>=4 else np.nan))
 out=pd.DataFrame(out);save(out,'controlled_state_summary')
 print(out[out.group.isin(['subtype','shared','cycling','seeds'])].round(4).to_string(index=False))
if __name__=='__main__':summary(compute())
