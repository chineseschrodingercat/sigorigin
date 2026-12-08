"""Trace assayed IFN genes in labeled patient pseudobulks before seeing clinical scores."""
from pathlib import Path
import json,numpy as np,pandas as pd
root=Path(__file__).resolve().parents[2];home=root/'phase7';out=home/'results'
a=np.load(root/'phase3/score_bridge/lineage_profiles.npz')
genes=pd.Index(a['genes']);meta=pd.DataFrame(a['keys'],columns=['cohort','patient','tissue','lineage'])
names=['Neutrophil','myeloid','epithelial','T_NK','B','stroma','other']
panel=json.loads((root/'phase6/inputs/gene_sets.json').read_text())['Neut_IFN15']
hall={r[0]:r[2:] for s in (root/'phase0/clinical/inputs/h.all.v2025.1.Hs.symbols.gmt').read_text().splitlines() if (r:=s.split('\t'))}
expanded=sorted(set(panel)|set(hall['HALLMARK_INTERFERON_ALPHA_RESPONSE'])|set(hall['HALLMARK_INTERFERON_GAMMA_RESPONSE']))
available=[g for g in expanded if g in genes];idx=genes.get_indexer(available)
profiles={};long=[]
for (co,patient,t),gr in meta.query("tissue in ['blood','tumor']").groupby(['cohort','patient','tissue']):
 counts=pd.DataFrame(a['counts'][gr.index],index=gr.lineage).reindex(names,fill_value=0).values
 library=counts.sum(axis=1);total=counts[:,idx].sum(axis=0)
 shares=np.divide(counts[:,idx],total,where=total[None,:]>0,out=np.full((len(names),len(idx)),np.nan))
 cpm=counts[:,idx]*1e6/np.maximum(library[:,None],1);other=(total-counts[0,idx])*1e6/(library.sum()-library[0])
 profiles[(co,patient,t)]=(counts,library)
 df=pd.DataFrame(shares.T,columns=names);df.insert(0,'gene',available);df=df.assign(cohort=co,patient=patient,tissue=t,total=total,ratio=(cpm[0]+.5)/(other+.5),myeloid_total=shares[0]+shares[1]);long.append(df)
d=pd.concat(long,ignore_index=True);tum=d[d.tissue.eq('tumor')]
s=tum.groupby(['cohort','gene']).agg(**{k:(k,'median') for k in names+['myeloid_total','ratio']},detected=('total',lambda x:(x>0).mean()),median_target=('total','median')).reset_index()
s['pass_rule']=(s.detected>=.8)&(s.Neutrophil>=.5)&(s.ratio>=2);s['within_15']=s.gene.isin(panel)
s.to_csv(out/'IFN_source_gene_summary.tsv',sep='\t',index=False)
d[d.gene.isin(panel)].to_csv(out/'NeutIFN15_gene_patient_sources.tsv',sep='\t',index=False)
tab=s[s.within_15].set_index(['gene','cohort'])
delta=(tab.epithelial-tab.myeloid_total).unstack()
g=pd.DataFrame({'CRC_difference':delta.CRC,'NSCLC_difference':delta.NSCLC,'balanced_difference':delta.mean(axis=1),
                'leading_CRC':tab[names].xs('CRC',level='cohort').idxmax(axis=1),'leading_NSCLC':tab[names].xs('NSCLC',level='cohort').idxmax(axis=1)})
g['group']=np.where(g.balanced_difference>0,'epithelial_leaning','myeloid_leaning');assert not (g.balanced_difference==0).any()
g.to_csv(out/'NeutIFN15_partition.tsv',sep='\t')
crc=s.query("cohort=='CRC' and pass_rule").gene.tolist();lung=s.query("cohort=='NSCLC' and pass_rule").gene.tolist()
sets={k:q.index.tolist() for k,q in g.groupby('group')}
for co in ['CRC','NSCLC']:
 for name,b in [('epithelial',g[co+'_difference']>0),('myeloid',g[co+'_difference']<=0)]:sets[f'{co}_{name}']=g.index[b].tolist()
sets.update(CRC_screen=crc, both_screen=sorted(set(crc)&set(lung)))
(home/'inputs/frozen_groups.json').write_text(json.dumps(sets,indent=2))
print(sets);print('available',len(available),'of',len(expanded))
# Within-platform patient-held-out expression recovery, identically scored across controls.
j=genes.get_indexer(panel);rows=[]
for (co,pat,t), (counts,lib) in profiles.items():
 frac=lib/lib.sum()
 observed=np.log2(1+counts[0,j]*1e6/lib[0]).mean()
 bulk=counts[:,j].sum(0)*1e6/lib.sum()
 for training in ['other_cancer','same_cancer_other_patients']:
  donors=[(cnt,dep) for (c,p,tis),(cnt,dep) in profiles.items() if tis==t and (c!=co if training=='other_cancer' else c==co and p!=pat)]
  ref=np.array([np.mean([cnt[k,j]*1e6/dep[k] for cnt,dep in donors if dep[k]],axis=0) if any(dep[k] for _,dep in donors) else np.zeros(len(j)) for k in range(len(names))])
  w=frac[:,None]*ref;weight=np.divide(w[0],w.sum(0),out=np.zeros(len(j)),where=w.sum(0)>0)
  pred=np.log2(1+bulk*weight/frac[0]).mean()
  rows.append((co,pat,t,training,observed,pred,np.log2(1+bulk).mean()))
df=pd.DataFrame(rows,columns='cohort patient tissue training observed inferred bulk'.split())
df.to_csv(out/'reference_recovery_patients.tsv',sep='\t',index=False)
cs=[]
for (co,t,train),q in df.groupby(['cohort','tissue','training']):
 cs.append((co,t,train,len(q),q.observed.corr(q.inferred,method='spearman'),q.observed.corr(q.bulk,method='spearman'),np.mean(abs(q.inferred-q.observed))))
res=pd.DataFrame(cs,columns='cohort tissue reference patients estimated_rho whole_rho mean_abs_error'.split());res.to_csv(out/'reference_recovery_summary.tsv',sep='\t',index=False);print(res.round(2).to_string(index=False))
