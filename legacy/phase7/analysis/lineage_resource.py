"""Audit 17 published state marker lists and two neutrophil comparators by patient."""
from pathlib import Path
import sys,json,numpy as np,pandas as pd
root=Path(__file__).resolve().parents[2];h=root/'phase7';out=h/'results'
sys.path.insert(0,str(root/'phase3/score_bridge'));from score_attribution import attribute
a=np.load(root/'phase3/score_bridge/lineage_profiles.npz');genes=pd.Index(a['genes'])
keys=pd.DataFrame(a['keys'],columns=['cohort','patient','tissue','lineage']);names=['Neutrophil','myeloid','epithelial','T_NK','B','stroma','other']
sets={};intended={}
for file,tag,family in [('ecotyper_Fibroblasts.tsv','Fibroblast','stroma'),('ecotyper_Monocytes.and.Macrophages.tsv','Monocyte/macrophage','myeloid')]:
 d=pd.read_csv(h/'inputs'/file,sep='\t');assert d.MaxFC.min()>0
 for k,p in d.groupby('State'):
  name=tag+' '+k;sets[name]=p.Gene.drop_duplicates().tolist();intended[name]=family
previous=json.loads((root/'phase6/inputs/gene_sets.json').read_text())
for name,key in [('NeutIFN-15','Neut_IFN15'),('Neutrophil abundance','NeuAbundance')]:sets[name]=previous[key];intended[name]='Neutrophil'
assert len(sets)==19
rec=[];coverage=[]
for name,gs in sets.items():
 idx=genes.get_indexer(gs)
 coverage.extend((name,intended[name],g,v>=0) for g,v in zip(gs,idx))
 present=idx[idx>=0];assert len(present)>0
 for (co,pat,t),gr in keys.query("tissue in ['blood','tumor']").groupby(['cohort','patient','tissue']):
  mat=pd.DataFrame(a['counts'][gr.index],index=gr.lineage).reindex(names,fill_value=0).values
  um=mat[:,present];total=um.sum()
  zero,whole,parts,_=attribute(mat,present)
  if not total or np.isclose(whole,zero):continue
  ss=parts/parts.sum();absu=um.sum(1)/total;det=um.sum(0)>0
  eq=(um[:,det]/um[:,det].sum(0)).mean(1)
  for lineage,frac,frac_score,frac_eq in zip(names,absu,ss,eq):
   rec.append((name,intended[name],len(gs),len(present),int(det.sum()),co,pat,t,lineage,int(total),frac,frac_score,frac_eq,lineage==names[np.argmax(parts)]))
d=pd.DataFrame(rec,columns='signature annotated_parent listed available expressed cohort patient tissue lineage molecules molecule_share score_share equal_gene_share largest_score_source'.split())
d.to_csv(out/'lineage_resource_patients.tsv',sep='\t',index=False)
pd.DataFrame(coverage,columns=['signature','annotated_parent','gene','in_common_universe']).to_csv(out/'lineage_resource_membership.tsv',sep='\t',index=False)
q=d[d.lineage==d.annotated_parent].groupby(['signature','annotated_parent','cohort','tissue'],sort=False)
summary=q.agg(patients=('patient','nunique'),source_leads=('largest_score_source','sum'),listed=('listed','first'),available=('available','first'),median_molecular_share=('molecule_share','median'),median_score_share=('score_share','median'),median_equal_gene_share=('equal_gene_share','median')).reset_index()
summary.to_csv(out/'lineage_resource_summary.tsv',sep='\t',index=False)
print(summary.query("tissue=='tumor' and cohort=='CRC'")[['signature','patients','source_leads','median_score_share']].round(2).to_string(index=False))
