"""GSVA sensitivity to deleting measured cells or their signature counts."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import gseapy
from sklearn.metrics import roc_auc_score
root=Path(__file__).resolve().parents[2];out=root/'phase6/results'
targets=json.loads((root/'phase6/inputs/gene_sets.json').read_text())['Neut_IFN15']
def score(frame):
 keep=frame.max(axis=1)>frame.min(axis=1)
 res=gseapy.gsva(data=frame.loc[keep],gene_sets={'NeutIFN15':targets},min_size=1,kcdf='Gaussian',mx_diff=True,abs_rnk=False,threads=3,outdir=None)
 return res.res2d.set_index('Name').ES.astype(float).reindex(frame.columns)
a=np.load(root/'phase3/clinical/results/CRC_baseline_lineage_counts.npz')
cl=pd.read_csv(root/'phase3/clinical/results/CRC_baseline_clinical_22.csv').set_index('ID').loc[a['patients']]
keep=cl.stage.isin(['II','III']).values; ids=a['patients'][keep]
c=a['counts'][keep]; assert c.shape[0]==19 and a['groups'][0]=='Neutrophil'
record={}
for k,mat in [('all',c.sum(axis=1)),('removed',c[:,1:].sum(axis=1))]:
 record[k]=pd.DataFrame(np.log2(1+1e6*mat/mat.sum(1)[:,None]).T,index=a['symbols'],columns=ids)
valid=np.logical_and.reduce([d.max(axis=1)>d.min(axis=1) for d in record.values()]); assert set(targets)<=set(a['symbols'][valid])
res=pd.DataFrame({k:score(d.loc[valid]) for k,d in record.items()})
res['pCR']=cl.loc[ids].pCR;res.rename_axis('patient').to_csv(out/'CRC_GSVA_removal.tsv',sep='\t')
print('removal',res['all'].corr(res.removed,method='spearman'),[roc_auc_score(res.pCR,res[k]) for k in record],(res['all'].rank()!=res.removed.rank()).sum())
a=np.load(root/'phase3/score_bridge/lineage_profiles.npz');key=pd.DataFrame(a['keys'],columns=['cohort','patient','tissue','lineage'])
ixgenes=pd.Index(a['genes']).get_indexer(targets);assert min(ixgenes)>=0
rows=[]
for co,group in key[key.tissue.isin(['blood','tumor'])].groupby('cohort'):
 frames={};labels=[]
 for (pat,tis),gr in group.groupby(['patient','tissue']):
  mix=a['counts'][gr.index].sum(0);lib=mix.sum()
  for lineage in ['all','Neutrophil','epithelial','myeloid','T_NK','stroma','B','other']:
   altered=mix.copy()
   if lineage!='all':
    altered[ixgenes]-=a['counts'][gr.index[gr.lineage.eq(lineage)]].sum(0)[ixgenes]
   col=f'{pat}-{tis}-{lineage}'
   frames[col]=np.log2(1+1e6*altered/lib); labels.append((col,co,pat,tis,lineage))
 fitted=score(pd.DataFrame(frames,index=a['genes']))
 for col,co,pat,tis,lin in labels:rows.append((co,pat,tis,lin,fitted[col],fitted[f'{pat}-{tis}-all']-fitted[col]))
r=pd.DataFrame(rows,columns='cohort patient tissue removed score score_loss'.split())
r.to_csv(out/'paired_GSVA_lineage_removal.tsv',sep='\t',index=False)
p=r.query("removed=='Neutrophil'").pivot(index=['cohort','patient'],columns='tissue',values='score_loss');print(p.groupby('cohort').median());print((p.blood>p.tumor).groupby('cohort').sum())
