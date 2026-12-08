"""Use per-lineage counts as truth for group inversion and cross-cohort imputation."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import nnls
from scipy.stats import spearmanr
import json
root=Path(__file__).resolve().parents[2]; out=root/'phase6/results'
a=np.load(root/'phase3/score_bridge/lineage_profiles.npz')
names=['Neutrophil','epithelial','myeloid','B','T_NK','stroma','other']
target=json.loads((root/'phase6/inputs/gene_sets.json').read_text())['Neut_IFN15']
idx=pd.Index(a['genes']).get_indexer(target);assert (idx>=0).all()
key=pd.DataFrame(a['keys'],columns=['cohort','patient','tissue','lineage'])
meta=[]; F=[]; full=[]; count=[]; cells=[]
for (c,p,t),ix in key.groupby(['cohort','patient','tissue']).indices.items():
 if t=='normal':continue
 mat=pd.DataFrame(a['counts'][ix],index=key.iloc[ix].lineage).reindex(names,fill_value=0).values
 n=pd.Series(a['cells'][ix],index=key.iloc[ix].lineage).reindex(names,fill_value=0).values
 mass=mat.sum(1); num=mat[:,idx]
 meta.append((c,p,t));F.append(mass/mass.sum());count.append(num);full.append(mass);cells.append(n)
F=np.array(F);count=np.array(count);full=np.array(full);cells=np.array(cells)
expr=np.divide(1e6*count,full[:,:,None],out=np.zeros_like(count,dtype=float),where=full[:,:,None]>0)
bulk=count.sum(1)*1e6/full.sum(1)[:,None]
meta=pd.DataFrame(meta,columns=['cohort','patient','tissue'])
rows=[];group_rows=[];tips=[]
def state(expr):return np.log2(1+expr).mean()
for (c,t),ix in meta.groupby(['cohort','tissue']).indices.items():
 train=np.where((meta.cohort!=c)&(meta.tissue==t))[0]
 # Reference concentrations use equal donor weights among donors carrying that lineage.
 ref=np.array([expr[train,j][full[train,j]>0].mean(0) if (full[train,j]>0).any() else np.zeros(len(idx)) for j in range(len(names))])
 for i in ix:
  weights=F[i,:,None]*ref
  alloc=np.divide(weights[0],weights.sum(0),out=np.zeros(len(idx)),where=weights.sum(0)>0)
  estimate=bulk[i]*alloc/F[i,0]
  other=1e6*count[i,1:].sum(0)/full[i,1:].sum()
  rows.append((c,meta.patient[i],t,state(expr[i,0]),state(estimate),state(other),state(bulk[i]),state(expr[i,1]) if full[i,1]>0 else None,F[i,0]))
  if t=='tumor':
   z=count[i].sum(1); assert z[0]>0
   largest=z[1:].max()/z[0]; half=z[1:].sum()/z[0]
   p=cells[i,0]/cells[i].sum()
   tips.append((c,meta.patient[i],p,largest,half,largest*p/(1-p+largest*p),half*p/(1-p+half*p)))
 # Group-level mixture inversion: N + other myeloid + all remaining measured sources.
 f=np.column_stack([F[ix,0],F[ix,2],1-F[ix,0]-F[ix,2]])
 assert np.linalg.matrix_rank(f)==3
 imputed=np.array([nnls(f,bulk[ix,j])[0] for j in range(len(idx))]).T
 true=expr[ix,0].mean(0)
 for g,u,v in zip(target,true,imputed[0]):
  group_rows.append((c,t,g,len(ix),np.linalg.cond(f),u,v))
pred=pd.DataFrame(rows,columns='cohort patient tissue observed inferred non_neutrophils whole epithelial neut_rna_fraction'.split())
pred.to_csv(out/'imputed_states.tsv',sep='\t',index=False)
pd.DataFrame(group_rows,columns='cohort tissue gene patients condition_number true_mean_cpm group_nnls_cpm'.split()).to_csv(out/'group_imputation.tsv',sep='\t',index=False)
tipping=pd.DataFrame(tips,columns='cohort patient observed_neut_cell_fraction largest_multiplier half_multiplier implied_largest_cell_fraction implied_half_cell_fraction'.split())
tipping.to_csv(out/'capture_thresholds.tsv',sep='\t',index=False)
print(tipping.groupby('cohort').median(numeric_only=True).round(3).to_string())
summary=[]
for (c,t),d in pred.groupby(['cohort','tissue']):
 g=pd.DataFrame(group_rows,columns=['cohort','tissue','gene','n','condition','truth','estimate']).query('cohort==@c and tissue==@t')
 summary.append([c,t,len(d),d.observed.corr(d.inferred,method='spearman'),d.inferred.corr(d.non_neutrophils,method='spearman'),d.whole.corr(d.observed,method='spearman'),np.abs(d.inferred-d.observed).mean(),(g.estimate==0).sum(),np.abs(np.log2(1+g.estimate)-np.log2(1+g.truth)).median(),g.condition.iloc[0]])
s=pd.DataFrame(summary,columns='cohort tissue n rho_own rho_non_neut rho_bulk_own mae_score group_zero_genes group_median_abs_log_error condition'.split())
s.to_csv(out/'imputation_summary.tsv',sep='\t',index=False);print(s.round(2).to_string(index=False))
