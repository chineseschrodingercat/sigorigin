"""A study-matched bulk reanalysis and a transparent group-simulation control."""
from pathlib import Path
import json,sys,numpy as np,pandas as pd,gseapy
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
root=Path(__file__).resolve().parents[2];h=root/'phase7';out=h/'results'
sys.path.insert(0,str(root/'lanes/capture'))
from pilot_imvigor210 import IFN15, IFNG6
panel=IFN15
sets={'Neut_IFN15':panel,'IFNg_6':IFNG6}
d=pd.read_csv(h/'inputs/IMvigor_package_counts.tsv.gz',sep='\t');cl=pd.read_csv(out/'IMvigor_348_specimen_crosswalk.tsv',sep='\t',dtype={'patient':str}).set_index('sample')
counts=d.loc[:,cl.index];library=counts.sum(0)
rates=counts.div(d.length,axis=0);rates=rates.div(rates.sum(0),axis=1)*1e6
tpm=rates.groupby(d.symbol,sort=False).sum();tpm=tpm[tpm.max(1)>tpm.min(1)]
def gs(mat,sets):
 obj=gseapy.gsva(data=mat,gene_sets=sets,kcdf='Gaussian',weight=1,mx_diff=True,abs_rnk=False,min_size=1,threads=2,outdir=None)
 return obj.res2d.pivot(index='Name',columns='Term',values='ES').astype(float).loc[mat.columns]
s=gs(np.log2(1+tpm),sets);obs=cl.join(s);v=obs[obs.source_response.isin(['CR','PR','SD','PD'])].copy()
y=v.source_response.isin(['CR','PR']).to_numpy();assert len(y)==298 and y.sum()==68
src=obs.copy();src.to_csv(out/'IMvigor_348_observed_GSVA.tsv',sep='\t')
# Work with measured gene-symbol counts adjusted to one common library depth.
norm=counts.div(library,axis=1)*np.median(library);norm=norm.groupby(d.symbol,sort=False).sum().loc[:,v.index]
cpm=counts.div(library,axis=1)*1e6;cpm=cpm.groupby(d.symbol,sort=False).sum().loc[:,v.index]
rng=np.random.default_rng(20261124)
ref=sorted(set(cpm.index[(cpm.ge(1).mean(1)>=.2)])-set(panel))
genes=panel+sorted(rng.choice(ref,2048,replace=False))
mu0=norm.loc[genes].to_numpy()
scale=np.maximum(np.median(library),1); mat=pd.DataFrame(np.log2(1+1e6*mu0/scale),index=genes,columns=v.index)
obsval=gs(mat,{'panel':panel})['panel'].to_numpy()
B=199;n_per=64
def theoretical_parts(z):
 mu=z.mean(1);var=z.var(1,ddof=1);alpha=np.maximum((var-mu)/np.maximum(mu*mu,1e-12),0);return mu,alpha
def draw(mu,alpha,rg):
 # Independent gene draws with the estimated group mean and variance.
 var=alpha>1e-8;rate=np.broadcast_to(mu,(n_per,len(mu))).copy()
 if var.any():rate[:,var]=rg.gamma(1/alpha[var],(mu*alpha)[var],size=(n_per,int(var.sum())))
 return rg.poisson(rate)
records=[];rg=np.random.default_rng(17292)
for b in range(B+1):
 labs=y.copy() if b==0 else rg.permutation(y)
 generated=[]
 for target in [False,True]:
  mu,alpha=theoretical_parts(mu0[:,labs==target]);generated.append(draw(mu,alpha,rg))
 sim=np.concatenate(generated);ss=gs(pd.DataFrame(np.log2(1+1e6*sim.T/scale),index=genes,columns=['S'+str(i) for i in range(n_per*2)]),{'panel':panel}).panel
 records.append((b,roc_auc_score(labs,obsval),roc_auc_score(np.repeat([0,1],n_per),ss)))
 pd.DataFrame(records,columns='label_draw observed_bulk_AUC simulated_bulk_AUC'.split()).to_csv(out/'group_NB_control.tsv',sep='\t',index=False) if b%25==0 else None
res=pd.DataFrame(records,columns='label_draw observed_bulk_AUC simulated_bulk_AUC'.split());res.to_csv(out/'group_NB_control.tsv',sep='\t',index=False)
(out/'group_NB_design.json').write_text(json.dumps({'scope':'bulk-only outcome-conditioned method-of-moments NB control; no cell-type imputation','background_count':2048,'genes':genes,'simulated_per_class':n_per,'permutations':B,'reference_seed':20261124,'permutation_and_simulation_seed':17292,'package_n_specimens':len(cl),'n_patients':int(cl.patient.nunique()),'evaluable':len(v),'positives':int(y.sum()),'package_full_AUC':{k:roc_auc_score(y,v[k]) for k in sets},'genes_full':len(tpm),'original_label':records[0],'null_quantiles':res.iloc[1:,1:].quantile([.025,.5,.975]).to_dict()},indent=2))
print('Complete',res.head(1).to_dict('records'),res.iloc[1:,1:].quantile([.025,.5,.975]).round(3).to_dict())
