"""Score each intact expression cohort without outcomes, then link clinical endpoints."""
from pathlib import Path
import sys, json
import numpy as np
import pandas as pd
import pymupdf
import gseapy
from scipy.special import expit
from scipy.optimize import minimize
from scipy.stats import chi2
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'phase6/results'
sys.path.insert(0,str(ROOT/'lanes/capture'))
from pilot_imvigor210 import IFN15,IFNG6,bootstrap_auc,CR,PR,SD,PD
sys.path.insert(0,str(ROOT/'phase1/clinical'))
from javelin_inputs import matrix
D=ROOT/'phase0/clinical/inputs'
page=pymupdf.open(ROOT/'phase6/inputs/Benci_mmc1.pdf')[1]
words=[w for w in page.get_text('words') if w[1]>110]
sets={'Neut_IFN15':IFN15,'IFNg_6':IFNG6,'ISG_RS':[w[4] for w in words if w[0]<120], 'IFNG_GS':[w[4] for w in words if w[0]>=120]}
assert len(sets['ISG_RS'])==38 and not set(sets['ISG_RS'])&set(sets['IFNG_GS'])
alpha=next(s for s in (D/'h.all.v2025.1.Hs.symbols.gmt').read_text().splitlines() if s.startswith('HALLMARK_INTERFERON_ALPHA_RESPONSE\t')).split('\t')[2:]
mcp=pd.read_csv(D/'MCPcounter_genes.txt',sep='\t')
sets.update(IFNalpha=[g for g in alpha if g not in IFN15],NeuAbundance=mcp.loc[mcp['Cell population'].eq('Neutrophils'),'HUGO symbols'].tolist())
(ROOT/'phase6/inputs/gene_sets.json').write_text(json.dumps(sets,indent=2))
alias={'WARS':'WARS1','WARS1':'WARS','FTSJD2':'CMTR1','MARCH1':'MARCHF1','PRIC285':'HELZ2','TENT5A':'FAM46A','FAM46A':'TENT5A'}
for cohort in ['IMvigor210','JAVELIN']:
 if cohort=='IMvigor210':
  raw=pd.read_csv(ROOT/'lanes/capture/data_mrna_seq_tpm.txt',sep='\t',index_col=0)
  raw=np.log2(1+raw.loc[raw.index.notna()].groupby(level=0,sort=False).mean())
 else:
  raw,title,_=matrix()
  assert 'log2 TPM' in title
  raw=raw.groupby(level=0,sort=False).mean()
 assert raw.columns.is_unique and np.isfinite(raw.to_numpy()).all()
 raw=raw.loc[raw.max(axis=1)>raw.min(axis=1)]
 mapping={k:{g:(g if g in raw.index else alias.get(g,'')) for g in gs} for k,gs in sets.items()}
 used={k:list(dict.fromkeys(v for v in m.values() if v in raw.index)) for k,m in mapping.items()}
 cov=[(k,g,v if v in raw.index else '') for k,m in mapping.items() for g,v in m.items()]
 pd.DataFrame(cov,columns=['set','source_symbol','matrix_symbol']).to_csv(OUT/f'{cohort}_coverage.tsv',sep='\t',index=False)
 assert len(used['Neut_IFN15'])==15 and len(used['IFNg_6'])==6
 print(cohort,raw.shape,{k:len(v) for k,v in used.items()},flush=True)
 gs=gseapy.gsva(data=raw,gene_sets=used,kcdf='Gaussian',weight=1,mx_diff=True,abs_rnk=False,min_size=1,max_size=500,threads=5,outdir=None)
 scores=gs.res2d.pivot(index='Name',columns='Term',values='ES').astype(float).reindex(raw.columns)
 for k in ['ISG_RS','IFNG_GS']:
  sub=raw.loc[used[k]]
  scores[k+'_metagene']=sub.sub(sub.mean(axis=1),axis=0).div(sub.std(axis=1),axis=0).mean()
 assert scores.notna().all().all()
 scores.rename_axis('sample').to_csv(OUT/f'{cohort}_scores.tsv',sep='\t')
 if cohort=='IMvigor210':
  cl=pd.read_csv(ROOT/'lanes/capture/data_clinical_sample.txt',sep='\t',comment='#',dtype={'SAMPLE_ID':str}).set_index('SAMPLE_ID')
  cl=cl.join(scores,how='inner',validate='one_to_one'); assert cl.PATIENT_ID.is_unique
  d=cl[cl.RESPONSE.isin([CR,PR,SD,PD])].copy()
  y=d.RESPONSE.isin([CR,PR]);assert len(d)==298
  auc=bootstrap_auc(d[scores.columns],y,20261122)
  fits=[]
  for refs in [['IFNg_6'],['ISG_RS','IFNG_GS'],['ISG_RS_metagene','IFNG_GS_metagene'],['IFNg_6','IFNalpha','NeuAbundance']]:
   def loglike(v):
    z=d[v];arr=np.column_stack([np.ones(len(z)),(z-z.mean())/z.std()]);target=y.astype(float).to_numpy()
    def objective(beta):
     link=arr@beta
     return np.logaddexp(0,link).sum()-target@link,arr.T@(expit(link)-target)
    res=minimize(objective,np.zeros(arr.shape[1]),jac=True,method='BFGS',options={'gtol':1e-7})
    assert np.max(np.abs(res.jac))<1e-5
    return -res.fun,res.x[-1]
   ll0,_=loglike(refs);ll1,beta=loglike(refs+['Neut_IFN15']);stat=2*(ll1-ll0)
   fits.append(dict(refs='+'.join(refs),lr=stat,p=chi2.sf(stat,1),coef=beta,odds_ratio=np.exp(beta)))
  (OUT/'IMvigor210_auc.json').write_text(json.dumps(auc,indent=2))
  pd.DataFrame(fits).to_csv(OUT/'IMvigor210_increment.tsv',sep='\t',index=False)
  d[scores.columns].corr(method='spearman').to_csv(OUT/'IMvigor210_correlations.tsv',sep='\t')

