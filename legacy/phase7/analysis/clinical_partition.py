"""Compare frozen lineage-leaning gene sets in two bulk clinical cohorts."""
from pathlib import Path
import json,sys,numpy as np,pandas as pd,gseapy
from scipy.special import expit
from scipy.optimize import minimize
from scipy.stats import chi2,spearmanr,rankdata
from sklearn.metrics import roc_auc_score,log_loss
from sklearn.model_selection import RepeatedStratifiedKFold
root=Path(__file__).resolve().parents[2];h=root/'phase7';out=h/'results'
sys.path.insert(0,str(root/'phase1/clinical'));from javelin_inputs import matrix
sets=json.loads((root/'phase6/inputs/gene_sets.json').read_text());groups=json.loads((h/'inputs/frozen_groups.json').read_text())
panel=sets['Neut_IFN15']
for k in ['epithelial_leaning','myeloid_leaning','CRC_epithelial','CRC_myeloid','CRC_screen']:sets[k]=groups[k]
for k in ['ISG_RS','IFNG_GS']:sets[k+'_disjoint']=[g for g in sets[k] if g not in panel]
alias={'WARS':'WARS1','WARS1':'WARS','FTSJD2':'CMTR1','MARCH1':'MARCHF1','PRIC285':'HELZ2','TENT5A':'FAM46A','FAM46A':'TENT5A'}
def fit(df,y):
 x=np.column_stack([np.ones(len(df)),df]);target=np.asarray(y,dtype=float)
 def obj(b):
  eta=x@b
  return np.logaddexp(0,eta).sum()-target@eta, x.T@(expit(eta)-target)
 o=minimize(obj,np.zeros(x.shape[1]),method='BFGS',jac=True)
 assert abs(o.jac).max()<2e-4
 return -o.fun,o.x
def nested(d,y,base,add):
 x=d[base+add];x=(x-x.mean())/x.std()
 ll0,_=fit(x[base],y);ll1,b=fit(x,y)
 return 2*(ll1-ll0),chi2.sf(2*(ll1-ll0),len(add)),b[-1]
for co in ['IMvigor210','JAVELIN']:
 if co=='JAVELIN':
  raw,title,_=matrix();assert 'log2 TPM' in title;raw=raw.groupby(level=0,sort=False).mean()
 else:
  raw=pd.read_csv(root/'lanes/capture/data_mrna_seq_tpm.txt',sep='\t',index_col=0)
  raw=np.log2(1+raw.loc[raw.index.notna()].groupby(level=0,sort=False).mean())
 raw=raw.loc[raw.max(axis=1)>raw.min(axis=1)];assert raw.columns.is_unique
 used={k:list(dict.fromkeys(g if g in raw.index else alias[g] for g in v if g in raw.index or alias.get(g) in raw.index)) for k,v in sets.items()}
 gs=gseapy.gsva(data=raw,gene_sets=used,kcdf='Gaussian',weight=1,mx_diff=True,abs_rnk=False,min_size=1,max_size=500,threads=4,outdir=None)
 scores=gs.res2d.pivot(index='Name',columns='Term',values='ES').astype(float).reindex(raw.columns)
 for k in ['ISG_RS','IFNG_GS','epithelial_leaning','myeloid_leaning','Neut_IFN15']:
  v=raw.loc[used[k]];scores[k+'_z']=v.sub(v.mean(axis=1),axis=0).div(v.std(axis=1),axis=0).mean()
 v2=pd.read_csv(root/f'phase6/results/{co}_scores.tsv',sep='\t',dtype={'sample':str}).set_index('sample')
 for k in ['Neut_IFN15','ISG_RS','IFNG_GS','IFNg_6','NeuAbundance']:assert np.allclose(scores[k],v2.loc[scores.index,k],atol=1e-10)
 scores.rename_axis('sample').to_csv(out/f'{co}_partition_scores.tsv',sep='\t')
 if co!='IMvigor210':continue
 cl=pd.read_csv(root/'lanes/capture/data_clinical_sample.txt',sep='\t',comment='#',dtype={'SAMPLE_ID':str}).set_index('SAMPLE_ID')
 d=cl.join(scores,how='inner');d=d[d.RESPONSE.isin(['Complete Response','Partial Response','Stable Disease','Progressive Disease'])]
 y=d.RESPONSE.isin(['Complete Response','Partial Response']);assert len(d)==298 and sum(y)==68
 rng=np.random.default_rng(20261123);bootidx=rng.integers(0,len(d),size=(2500,len(d)));base_score=d.Neut_IFN15.to_numpy()
 cp=[];boot={}
 for k in ['ISG_RS','ISG_RS_disjoint','IFNG_GS','IFNG_GS_disjoint','NeuAbundance','CRC_screen','epithelial_leaning','myeloid_leaning']:
  vals=d[k].to_numpy()
  def rhos(a,b):
   a=rankdata(a,axis=1);b=rankdata(b,axis=1);a-=a.mean(axis=1)[:,None];b-=b.mean(axis=1)[:,None]
   return (a*b).sum(1)/np.sqrt((a*a).sum(1)*(b*b).sum(1))
  draws=rhos(base_score[bootidx],vals[bootidx]);boot[k]=draws
  cp.append([k,len(used[k]),len(set(used[k])&set(panel)),spearmanr(base_score,vals).statistic,*np.quantile(draws,[.025,.975])])
 dif=boot['ISG_RS']-boot['NeuAbundance'];cp.append(['ISG_RS_minus_abundance',None,None,cp[0][3]-next(r[3] for r in cp if r[0]=='NeuAbundance'),*np.quantile(dif,[.025,.975])])
 pd.DataFrame(cp,columns='comparator genes shared_with_15 rho_or_difference low high'.split()).to_csv(out/'IMvigor_correlations.tsv',sep='\t',index=False)
 tests=[]
 for method,reference,e,m in [('GSVA',['ISG_RS','IFNG_GS'],'epithelial_leaning','myeloid_leaning'),('metagene',['ISG_RS_z','IFNG_GS_z'],'epithelial_leaning_z','myeloid_leaning_z'),('disjoint_refs',['ISG_RS_disjoint','IFNG_GS_disjoint'],'epithelial_leaning','myeloid_leaning'),('CRC_partition',['ISG_RS','IFNG_GS'],'CRC_epithelial','CRC_myeloid')]:
  for ctx,base,ad in [('add_epithelial',reference,[e]),('add_myeloid',reference,[m]),('joint',reference,[e,m]),('unique_epithelial',reference+[m],[e]),('unique_myeloid',reference+[e],[m]),('add_full',reference,['Neut_IFN15'])]:
   lr,p,coef=nested(d,y,base,ad);tests.append([method,ctx,'+'.join(base),'+'.join(ad),len(ad),lr,p,coef])
 pd.DataFrame(tests,columns='method comparison base added df LR P last_log_OR_per_SD'.split()).to_csv(out/'IMvigor_partition_tests.tsv',sep='\t',index=False)
 models={'Benci':['ISG_RS','IFNG_GS'],'Benci_full':['ISG_RS','IFNG_GS','Neut_IFN15'],'Benci_subsets':['ISG_RS','IFNG_GS','epithelial_leaning','myeloid_leaning']}
 splits=list(RepeatedStratifiedKFold(n_splits=5,n_repeats=10,random_state=20261123).split(d,y));rows=[]
 for nm,v in models.items():
  for rep in range(10):
   pred=np.zeros(len(d))
   for tr,te in splits[rep*5:(rep+1)*5]:
    train=d[v].iloc[tr];mu=train.mean();sd=train.std();_,b=fit((train-mu)/sd,y.iloc[tr])
    pred[te]=expit(b[0]+((d[v].iloc[te]-mu)/sd).values@b[1:])
   rows.append([nm,rep,roc_auc_score(y,pred),log_loss(y,pred)])
 pd.DataFrame(rows,columns='model repeat AUC log_loss'.split()).to_csv(out/'IMvigor_coefficient_crossfit.tsv',sep='\t',index=False)
 metrics=[]
 for k in ['Neut_IFN15','epithelial_leaning','myeloid_leaning','CRC_screen']:
  metrics.append([k,roc_auc_score(y,d[k]),spearmanr(d[k],d.NeuAbundance).statistic,spearmanr(d[k],d.ISG_RS).statistic])
 pd.DataFrame(metrics,columns='panel AUC rho_abundance rho_ISG_RS'.split()).to_csv(out/'IMvigor_panel_metrics.tsv',sep='\t',index=False)
 # Outcome-label null for observed outcome-blind scores, retaining class counts.
 from scipy.stats import rankdata
 rk=rankdata(base_score);npos=int(y.sum());nneg=len(d)-npos;perms=[]
 for j in range(5000):
  pos=rng.choice(len(d),size=npos,replace=False);perms.append((rk[pos].sum()-npos*(npos+1)/2)/(npos*nneg))
 pd.DataFrame({'AUC':perms}).to_csv(out/'IMvigor_fixed_score_permutations.tsv',sep='\t',index=False)
 print('finished IMvigor',flush=True)
