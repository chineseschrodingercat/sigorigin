from provenance import *
from lcm import pair_delta
from sigorigin.audit import _shapley_7
def mapped(mapper,gi):
    by=mapper.mapgenes(gi)
    result={}; rows=[]
    for s in meta.index:
        gl=members[s];canon=list(dict.fromkeys([mapper.resolve(g)[0] for g in gl]))
        corrected=[by[c] for c in canon if c in by]
        old=[g for g in gl if g in gi]
        result[s]=corrected
        rows.append(dict(signature=s,n_symbols=len(gl),n_unique_keys=len(canon),matched_before=len(old),matched_after=len(corrected),old_only=';'.join(sorted(set(old)-set(corrected))),new_only=';'.join(sorted(set(corrected)-set(old))),duplicate_slots=len(old)-len({mapper.resolve(g)[0] for g in old})))
    return result,pd.DataFrame(rows)
def atlas_compare():
    from states import gran
    mapper=Normalize()
    dat=read_atlas(False);pat=patient_table();cn=pat.groupby('cohort').cancer.first().to_dict()
    old=pat.set_index(['cohort','patient','signature'])
    rows=[];allcov=[]
    for co,(g,mm) in dat.items():
        hit,cov=mapped(mapper,g);allcov.append(cov.assign(cohort=co))
        for s in meta.index:
            genes=hit[s];p=meta.loc[s,'named_parent'];i=LIN.index(p)
            if p=='Neutrophil' and cn[co] not in gran:continue
            ix=np.sort(g.get_indexer(genes))
            if len(ix)<2:continue
            different=set(genes)!=set(members[s])&set(g)
            for donor,m in mm.items():
                if m[:,ix].sum()==0:continue
                key=(co,donor,s)
                if key in old.index and not different:
                    win=old.loc[key,'leading_lineage'];share=old.loc[key,'parent_score_share'];mol=old.loc[key,'parent_mol_share']
                else:
                    phi=_shapley_7(m,ix)
                    win=LIN[np.argmax(phi)];share=phi[i];mol=m[i,ix].sum()/m[:,ix].sum()
                rows.append(dict(cohort=co,patient=donor,signature=s,lead=win==p,leader=win,shapley=share,mol=mol))
    d=pd.DataFrame(rows)
    save(pd.concat(allcov),'alias_by_cohort');save(d,'alias_harmonized')
    prev=pat[(pat.named_parent!='Neutrophil')|pat.cancer.isin(gran)]
    tmp=prev.merge(d,on=['signature','cohort','patient'],how='outer',indicator=True,validate='1:1')
    both=tmp[tmp['_merge']=='both'];diff=(both.parent_leads!=both.lead).sum();any_diff=(both.leading_lineage!=both.leader).sum()
    print('AGREEMENT',tmp['_merge'].value_counts().to_dict(),diff,any_diff,flush=True)
    agg=d.groupby('signature').lead.mean().rename('harmonized').to_frame().join(prev.groupby('signature').parent_leads.mean().rename('original')).join(meta[['design_type','named_parent']])
    agg['diff']=agg.harmonized-agg.original
    print(agg.groupby('design_type').median(numeric_only=True).round(4))
    print(agg.loc[agg['diff'].abs().nlargest(8).index,['original','harmonized','diff']])
    print('changed fail',agg.index[agg.original.ge(.5)!=agg.harmonized.ge(.5)].tolist())
    save(agg.reset_index(),'alias_effect')
    a=pd.concat(allcov); print('duplicate slots',a.duplicate_slots.sum(),(a.duplicate_slots>0).sum())
def lcm_compare():
    mapper=Normalize()
    # The two Columbia deposits can share participants. Assess expression-based overlap at aggregate level only.
    # No crosswalk intended for identifying any person.
    raw={};r=[];check=[]
    for tag in ['GSE93326','GSE143584']:
        m=pd.read_table(next((D/tag).glob('*Counts*gz')),index_col=0,keep_default_na=False)
        md=pd.read_table(O/(tag+'_included.tsv'),index_col=0,dtype={'patient_id':str})
        hit,cov=mapped(mapper,m.index);save(cov,tag+'_alias_coverage')
        m=m.loc[:,md.index]
        raw[tag]=(m,md)
    shared=sorted(set.intersection(*[set(v[0].index) for v in raw.values()]))
    # Conservative overlap screen on within-compartment residual profiles after removing signature genes.
    # Distinct methods may prevent a match. Use uniqueness only for sensitivity, never pool subjects.
    old,new=raw
    retained={}
    for comp in ['Epithelium','Stroma']:
        gl=sorted(set(shared)-set([g for gl in members for g in gl]))
        expr=[];cols=[]
        for tag,(m,md) in raw.items():
            names=md.index[md.compartment==comp]
            x=np.log2(1+1e6*m.loc[gl,names]/m[names].sum(axis=0))
            expr.append(x);cols.append(md.loc[names,'patient_id'].to_numpy())
        use=(expr[0].median(axis=1)>1)&(expr[1].median(axis=1)>1)
        u,v=[a.loc[use].sub(a.loc[use].mean(axis=1),axis=0).to_numpy() for a in expr]
        co=np.corrcoef(u.T,v.T)[:u.shape[1],u.shape[1]:]
        mx=co.argmax(axis=0);mm=co.argmax(axis=1);imax=co.max(axis=0)
        mask=(mm[mx]==np.arange(len(mx)))&(imax>=.5)
        retained[comp]=set(cols[1][~mask])
        check.append(dict(compartment=comp,n1=u.shape[1],n2=v.shape[1],features=use.sum(),mutual_nn=(mm[mx]==np.arange(len(mx))).sum(),mutual_nn_r05=mask.sum(),max_r=np.max(co),med_best=np.median(imax),median_all=np.median(co.ravel())))
    save(pd.DataFrame(check),'CUMC_overlap_diagnostic')
    print(check)
    keep=set.intersection(*retained.values())
    for tag,(m,md) in raw.items():
        hit,cov=mapped(mapper,m.index)
        train=patient_table().query('cancer!="PDAC"')
        tr=train.leading_lineage.eq('epithelial').groupby(train.signature).mean()
        panels=meta[meta.named_parent!='epithelial'].index
        for key,y in [('rank',m.rank(pct=True)),('logCPM',np.log2(1+1e6*m/m.sum(axis=0)))]:
            for label,lists in [('strict',members),('harmonized',hit),('common_both', {s:list(set(members[s])&set(shared)) for s in panels})]:
                q=pd.DataFrame({s:y.loc[h].mean() for s in panels if len(h:=[g for g in lists[s] if g in y.index])>=2})
                dx=pair_delta(q,md)
                for subset,frame in [('all',dx)]+([('exclude_any_cross_deposit_similarity',dx.loc[dx.index.isin(keep)])] if tag==new else []):
                    for s in [f5,f3,tg]:
                        r.append(dict(tag=tag,metric=key,subset=subset,mapping=label,signature=s,n_matched_genes=len(set(lists[s])&set(y.index)),n_panels=len(frame.columns),rho_vs_nonPDAC=rho(tr[frame.columns],frame.median()),**stats(frame[s])))
    result=pd.DataFrame(r);save(result,'LCM_robustness')
    print(result[(result.signature==f5)].round(4)[['tag','metric','subset','mapping','n_matched_genes','n','n_positive','rho_vs_nonPDAC']].to_string(index=False))
if __name__=='__main__':lcm_compare();atlas_compare()
