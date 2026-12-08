"""Exact integer capture multipliers and an external-donor restoration experiment."""
from pathlib import Path
import json,numpy as np,pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
import gseapy
root=Path(__file__).resolve().parents[2];h=root/'phase7';out=h/'results'
panel=json.loads((root/'phase6/inputs/gene_sets.json').read_text())['Neut_IFN15']
a=np.load(root/'phase3/clinical/results/CRC_baseline_lineage_counts.npz');labels=pd.read_csv(root/'phase3/clinical/results/CRC_baseline_clinical_22.csv').set_index('ID').loc[a['patients']]
kept=labels.stage.isin(['II','III']).values;meta=labels[kept];ys=meta.pCR.to_numpy();assert len(meta)==19 and sum(ys)==12 and a['groups'][0]=='Neutrophil'
c=a['counts'][kept];genes=pd.Index(a['symbols']);idx=genes.get_indexer(panel);rest=c[:,1:].sum(1).astype('int64');neut=c[:,0].astype('int64');limit=10000
def direct(x,idx):
 sorted_x=np.sort(x)
 return ((np.searchsorted(sorted_x,x[idx],'left')+np.searchsorted(sorted_x,x[idx],'right')+1)/2).mean()/len(x)
def integer_scores(b,n):
 d=np.zeros(limit+1)
 for j in idx:
  slope=n[j]-n;base=b[j]-b;use=slope!=0
  sign=np.sign(slope[use]);num=-base[use]*sign;den=abs(slope[use]);q,r=np.divmod(num,den)
  for event,v in ((q[r==0],sign[r==0]/2),(q[r==0]+1,sign[r==0]/2),(q[r!=0]+1,sign[r!=0])):
   good=(event>=1)&(event<=limit);np.add.at(d,event[good],v[good])
 scores=direct(b,idx)+d.cumsum()/(len(idx)*len(b))
 for k in [0,1,2,20,509,limit]:assert np.isclose(scores[k],direct(b+k*n,idx),atol=1e-12)
 return scores
values=np.column_stack([integer_scores(b,n) for b,n in zip(rest,neut)]);assert np.allclose(values[1],meta.NeutIFN15)
def auc(scores,ys):
 ranks=rankdata(scores,axis=-1);n=sum(ys);return (ranks[...,ys].sum(axis=-1)-n*(n+1)/2)/(n*(len(ys)-n))
rounded=np.round(values,13);ranks=rankdata(rounded,axis=1)
curve=pd.DataFrame({'multiplier':np.arange(limit+1),'AUC':auc(rounded,ys),'changed_ranks':(ranks!=ranks[1]).sum(1),'max_rank_shift':abs(ranks-ranks[1]).max(1)})
curve.to_csv(out/'CRC_capture_multiplier_curve.tsv',sep='\t',index=False)
sel=[0,1,2,5,10,20,50,100,500];gsres=[]
for k in sel:
 mat=rest+k*neut;frame=pd.DataFrame(np.log2(1+1e6*mat/mat.sum(1)[:,None]).T,index=genes,columns=meta.index)
 # Same gene universe for all multiplier sensitivities.
 if k==0:
  fixed=np.logical_and.reduce([z.max(0)>z.min(0) for z in [np.log2(1+1e6*(rest+j*neut)/(rest+j*neut).sum(1)[:,None]) for j in sel]])
 g=gseapy.gsva(data=frame.loc[fixed],gene_sets={'panel':panel},min_size=1,kcdf='Gaussian',weight=1,mx_diff=True,threads=3,outdir=None)
 gsres.append(g.res2d.set_index('Name').ES.astype(float).loc[meta.index].values)
gsres=np.vstack(gsres);gr=rankdata(gsres,axis=1);pd.DataFrame({'multiplier':sel,'AUC':auc(gsres,ys),'changed_ranks':(gr!=gr[1]).sum(1)}).to_csv(out/'CRC_capture_GSVA.tsv',sep='\t',index=False)
src=np.load(root/'phase3/score_bridge/lineage_profiles.npz');m=pd.DataFrame(src['keys'],columns='cohort patient tissue lineage'.split())
donors=m.query("cohort=='CRC' and tissue=='tumor' and lineage=='Neutrophil'");shared=genes.intersection(src['genes'],sort=False)
x=rest[:,genes.get_indexer(shared)].astype(float);x/=x.sum(1)[:,None]
n=src['counts'][donors.index][:,pd.Index(src['genes']).get_indexer(shared)].astype(float);n/=n.sum(1)[:,None];ix=shared.get_indexer(panel);assert min(ix)>=0
rng=np.random.default_rng(9441);ass=rng.integers(len(n),size=(1000,len(x)));patient=np.arange(len(x));summary=[];allrows=[];base=np.array([direct(v,ix) for v in x]);baseauc=auc(base,ys)
for f in [0,.001,.0025,.005,.01,.025,.05,.1,.2,.4,.6,.8]:
 grid=np.array([[direct((1-f)*v+f*w,ix) for w in n] for v in x]);scores=grid[patient,ass];au=auc(scores,ys);diff=au-baseauc
 for i,val in enumerate(au):allrows.append((i,f,val))
 summary.append((f,len(shared),baseauc,*np.quantile(au,[.025,.5,.975]),np.mean(diff<=-.05),np.mean(abs(diff)>=.05)))
pd.DataFrame(allrows,columns='assignment restored_RNA_fraction AUC'.split()).to_csv(out/'CRC_donor_restoration_draws.tsv',sep='\t',index=False)
summary=pd.DataFrame(summary,columns='restored_RNA_fraction shared_genes baseline_AUC AUC_q025 AUC_median AUC_q975 proportion_loss_005 proportion_change_005'.split())
summary.to_csv(out/'CRC_donor_restoration.tsv',sep='\t',index=False)
for mask in [curve.changed_ranks>0,curve.AUC!=curve.AUC[1],abs(curve.AUC-curve.AUC[1])>=.05,curve.AUC<=curve.AUC[1]-.05]:
 print(curve[(curve.multiplier>=2)&mask].head(1).to_dict('records'))
print(summary.iloc[[0,6,7,8]].to_string(index=False))
