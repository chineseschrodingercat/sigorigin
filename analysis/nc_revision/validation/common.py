from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import spearmanr,rankdata,binomtest
import os,sys
REPO=Path(__file__).resolve().parents[3]
if 'SIGORIGIN_WORK' not in os.environ:raise RuntimeError('Run replay.py first, then set SIGORIGIN_WORK to its output directory.')
W=Path(os.environ['SIGORIGIN_WORK']).resolve()
ROOT=Path(os.environ.get('SIGORIGIN_PROJECT',W)).resolve()
D=W/'evidence'
O=W/'results'
Q=W/'qa'
SOURCE=W/'source'
S=SOURCE/'pan_literature_audit'
P=W/'packet'
sys.path.insert(0,str(REPO/'tools/sigorigin'))
def tab(n):
 return pd.read_csv(S/(n+'.tsv'),sep='\t')
def save(df,name):
 df.to_csv(O/(name+'.tsv'),sep='\t',index=False,lineterminator='\n')
catalog=tab('oa_compendium_catalog').set_index('signature')
members=tab('oa_compendium_membership').groupby('signature',sort=False).gene.agg(list)
I='Lineage_identity'; H='Within_lineage_shared_pathway'
f5='Fibroblast S05';f3='Fibroblast S03';tg='Pan-F-TBRS (CAF)'
meta=catalog.drop(index=['IFN-gamma-6'])
assert len(meta)==140 and (catalog.n_genes==members.map(len).reindex(catalog.index)).all()
def patient_table():
 t=pd.read_csv(S/'pan_literature_9cancers_patients.tsv.gz',sep='\t')
 return t[(t.tissue=='tumor')&(t.signature!='IFN-gamma-6')].copy()
def score(x,method='rank'):
 assert x.index.is_unique and x.columns.is_unique
 assert np.isfinite(x.to_numpy()).all()
 if method=='rank':y=x.rank(pct=True)
 elif method=='logCPM':y=np.log2(1+x.div(x.sum())*1e6)
 elif method=='detection':y=x.gt(0).astype(float)
 elif method=='log':y=np.log2(1+x)
 else:raise KeyError(method)
 return pd.DataFrame({s:y.loc[lst].mean() for s in meta.index if len(lst:=[g for g in members[s] if g in y.index])>=2})
def ci(x):
 return np.nanpercentile(x,[2.5,97.5])
def stats(x,seed=20261211,b=5000):
 x=np.asarray(x);x=x[np.isfinite(x)]
 r=np.random.default_rng(seed)
 l,u=ci(np.median(r.choice(x,size=(b,len(x))),axis=1))
 a=int((x>1e-12).sum());m=int((x< -1e-12).sum())
 return dict(n=len(x),n_positive=a,n_negative=m,n_ties=len(x)-a-m,median=np.median(x),boot_lo=l,boot_hi=u,p_sign=binomtest(a,a+m).pvalue if a+m else np.nan)
def corr_vec(x,y,rank=True):
 if rank:x,y=rankdata(x,axis=0),rankdata(y,axis=0)
 x=x-x.mean(axis=0);y=y-y.mean(axis=0)
 with np.errstate(all='ignore'):return (x*y).sum(axis=0)/np.sqrt((x*x).sum(axis=0)*(y*y).sum(axis=0))
def rho(x,y):
 return spearmanr(x,y,nan_policy='omit').statistic
