"""Pre-token positive control on the actual frozen mixtures. Secondary scoring implementation."""
from pathlib import Path
import sys,json
import gseapy,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from cohort import HOME,load_cohort,SETS
from science import auc
expr,labs,_=load_cohort()
x=np.log2(1+expr);x=x[x.max(1)>x.min(1)]
g=gseapy.gsva(data=x,gene_sets=SETS,kcdf='Gaussian',mx_diff=True,abs_rnk=False,weight=1,min_size=1,max_size=500,threads=4,outdir=None)
z=g.res2d.pivot(index='Name',columns='Term',values='ES').astype(float).loc[labs.index]
values={k:auc(labs.observed,z[k]) for k in SETS}
audit={"scope":"observed whole-tumor controls on the 298-patient GSVA reference; no CIBERSORTx output",
       "backend":"GSEApy "+gseapy.__version__,"n":len(z),"variable_genes":len(x),"true_patient_AUC":values,
       "fixed_score_null_95pct":{k:np.quantile([auc(labs[c],z[k]) for c in labs if c!='observed'],[.025,.975]).tolist() for k in SETS}}
(HOME/'qa/real_bulk_control.json').write_text(json.dumps(audit,indent=2));print(audit)
