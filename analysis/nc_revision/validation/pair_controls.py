"""Disentangle expression strength, seed overlap and patient weighting in the controlled experiment."""
from states import *
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
def matset(h,filtered,cols):
    mats=h[cols].copy()
    if 'positive_CPM' in cols:mats['positive_CPM']=np.log1p(mats.positive_CPM)
    if len(cols)>1:mats=(mats-mats.mean())/mats.std()
    a=mats.loc[filtered];b=mats.drop(index=filtered)
    rr,cc=linear_sum_assignment(cdist(a,b,metric='cityblock' if len(cols)==1 else 'euclidean'))
    assert len(cc)==20 and np.array_equal(rr,np.arange(20))
    return b.iloc[cc].index.tolist()
def prepctrl():
    defs=tab('r1m2_derived_paired_signatures')
    z=pd.read_table(O/'discovery_strict_candidates.tsv')
    zd=pd.read_table(O/'donor_balanced_candidates.tsv')
    mm=modules();gs=[];xout=[];extra=[]
    for i,h in z.groupby('pair'):
        rr=defs.loc[i];h=h.set_index('gene')
        assert h.index.is_unique
        it=rr.state_name
        fam=it if it in SEEDS else 'Cycling' if rr.state_class=='Shared_pathway_state' else 'subtype'
        seed=set(SEEDS.get(it,[]))
        w=rr.within_genes.split(';');c=rr.cross_genes.split(';')
        assert h.index[:20].tolist()==w and h[h.R>=3].index[:20].tolist()==c
        clean=h[~h.index.isin(seed)]
        b=zd[zd.pair==i].set_index('gene')
        rules={'within':w,'cross':c,'match_fc':matset(h,c,['logFC']),'match_fc_det':matset(h,c,['logFC','detection','positive_CPM']),
               'clean_w':clean.index[:20].tolist(),'clean_c':clean[clean.R>=3].index[:20].tolist(),
               'balanced_w':b.index[:20].tolist(),'balanced_c':b[b.R>=3].index[:20].tolist()}
        for label,t in rules.items():
            ref=b if label.startswith('balanced') else h
            v=ref.loc[t]
            if label in ['match_fc','match_fc_det']:
                fc_err=np.abs(h.loc[c].logFC.to_numpy()-v.logFC.to_numpy())
                for j in range(len(v)):
                    extra.append(dict(pair=i,method=label,filtered=c[j],matched=t[j],fc_filtered=h.loc[c[j],'logFC'],fc_matched=v.iloc[j].logFC,R_filtered=h.loc[c[j],'R'],R_matched=v.iloc[j].R))
            else:fc_err=np.array([np.nan])
            xout.append(dict(pair=i,cohort=rr.discovery_cohort,parent=rr.parent_lineage,state=it,family=fam,method=label,genes=';'.join(t),k=len(t),median_logFC=v.logFC.median(),median_det=v.detection.median(),median_CPM=v.positive_CPM.median(),median_R=v.R.median(),n_specific=(v.R>=3).sum(),matched_fc_abs_median=np.median(fc_err),matched_fc_abs_max=np.max(fc_err),seeds=len(seed&set(t)),in_within=len(set(t)&set(w)),in_cross=len(set(t)&set(c))))
        rules={k:v for k,v in rules.items() if len(v)==20}
        pooled={g for gl in rules.values() for g in gl}
        orig_disjoint=[s for s in rr.ref_state_top100.split(';') if s not in set(w+c)][:40]
        assert len(orig_disjoint)==40
        ext=[]
        if fam!='subtype':
            external={'Cycling':'HALLMARK_G2M_CHECKPOINT','Stress_HSP':'REACTOME_HSF1_DEPENDENT_TRANSACTIVATION','IFN':'HALLMARK_INTERFERON_ALPHA_RESPONSE'}[fam]
            ext=sorted(set(mm[external])-seed-pooled)
            assert not set(ext)&pooled
        gs.append((i,rr,fam,rules,ext))
    t=pd.DataFrame(xout);save(t,'pair_rules');save(pd.DataFrame(extra),'pair_match')
    return gs
def run(data,tag=''):
   res=[];by=[];exts=[]
   C=by_disease(data)
   controls=prepctrl()
   for i,rr,fam,rules,ext in controls:
      par=rr.parent_lineage;li=LIN.index(par);anch=members[ANCHOR[par]]
      info=dict(pair=i,parent=par,discovery=rr.discovery_cancer,state=rr.state_name,family=fam,group='shared' if fam!='subtype' else 'subtype',label=rr.state_definition)
      exts.append(dict(**info,external_n=len(ext),genes=';'.join(ext)))
      for c,people in C.items():
        if c==rr.discovery_cancer or (c=='GSE131907' and rr.discovery_cancer=='NSCLC') or (par=='Neutrophil' and c not in gran):continue
        source='new' if c.startswith('GSE') or c=='PCa24' else 'atlas'
        cell=[];ab=[];mods=[];ls={};vs={}
        for t in rules.keys():ls[t]=[];vs[t]=[]
        for co,p,g,m,tot,rk in people:
            if li in rk:
                ab.append(point(g,rk[li],anch))
                mods.append(point(g,rk[li],ext,5))
                cell.append(len(g.intersection(ext)))
            used={}
            for lab,genes in rules.items():
                key=tuple(genes)
                if key not in used:
                    ix=g.get_indexer(genes);ix=ix[ix>=0]
                    used[key]=lead(ix,m,li)
                ls[lab].append(used[key])
                if li in rk:
                    vs[lab].append(point(g,rk[li],genes))
        for alg in rules:
            y=np.asarray(ls[alg])
            r=part(vs[alg],mods,ab) if len(mods)>=5 and len(ext)>=5 else np.nan
            by.append(dict(**info,source=source,cancer=c,rule=alg,patients=len(y),eligible=np.isfinite(y).sum(),n_lead=np.nansum(y),lead=np.nanmean(y),rho=r,ext_n=min(cell) if cell else np.nan,n_rho=np.isfinite(mods).sum()))
      block=pd.DataFrame([b for b in by if b['pair']==i])
      for sr,h in block.groupby('source'):
          for code,first,second in [('original','within','cross'),('no_seeds','clean_w','clean_c'),('balanced','balanced_w','balanced_c'),('match_logFC','match_fc','cross'),('match_3','match_fc_det','cross')]:
             a=h[h.rule==first].set_index('cancer');b=h[h.rule==second].set_index('cancer')
             if a.empty or b.empty:continue
             assert a.index.equals(b.index)
             use=a.rho.notna()&b.rho.notna()
             def med(t):return t.rho[use].median() if use.any() else np.nan
             def leadership(t):return t.n_lead.sum()/t.eligible.sum()
             x1,x2=leadership(a),leadership(b)
             r1,r2=med(a),med(b)
             res.append(dict(**info,source=sr,comparison=code,cancer_n=len(a),n_first=a.eligible.sum(),n_second=b.eligible.sum(),n_state_cancers=use.sum(),n_state_genes=len(ext),lead_first=x1,lead_second=x2,lead_change=x2-x1,state_first=r1,state_second=r2,state_change=r2-r1))
             if sr=='atlas' and code=='original':
                 gold=tab('r1m2_controlled_derivation_heldout').loc[i]
                 assert abs(gold.held_leads_within-100*x1)<1e-8 and abs(gold.held_leads_cross-100*x2)<1e-8
      print('pair',i,fam,len(ext),'genome-independent gene choice',len(rules),flush=True)
   save(pd.DataFrame(by),tag+'pair_variants_cancers');save(pd.DataFrame(exts),tag+'pair_variants_modules')
   da=pd.DataFrame(res);save(da,tag+'pair_variants')
   sums=[]
   for (sr,con),q in da.groupby(['source','comparison']):
       for title,g in [('all',q),('shared',q[q.group=='shared']),('subtype',q[q.group=='subtype']),('seeds',q[q.label.ne('author_subtype')]),('cycling',q[q.family=='Cycling']),('IFN',q[q.family=='IFN']),('stress',q[q.family=='Stress_HSP'])]:
           for end in ['lead','state']:
               x=g.dropna(subset=[end+'_change'])
               if x.empty:continue
               delta=x[end+'_change']
               sums.append(dict(source=sr,comparison=con,subset=title,measure=end,n=len(delta),first=x[end+'_first'].median(),second=x[end+'_second'].median(),median_delta=delta.median(),up=(delta>1e-9).sum(),down=(delta< -1e-9).sum(),ties=(np.abs(delta)<=1e-9).sum()))
   su=pd.DataFrame(sums);save(su,tag+'pair_variants_summary')
   print(su.query("subset=='shared' or (subset=='seeds' and comparison=='no_seeds')").round(4).to_string(index=False))
def main():
    a=inputs()
    z=np.load(O/'PCa24_umi.npz')
    a['PCa24']=(pd.Index(z['genes']),dict(zip(z['donors'],z['mat'])))
    run(a)
if __name__=='__main__':main()
