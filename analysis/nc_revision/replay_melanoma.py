from pathlib import Path
import pandas as pd, numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

import argparse
parser=argparse.ArgumentParser(description='Recompute response AUCs on pretreatment, response-evaluable patients using the archived melanoma-excluded gene lists.')
parser.add_argument('data_root', type=Path, help='Project data directory containing the archived study matrices and sample crosswalks')
parser.add_argument('output_dir', type=Path)
args=parser.parse_args()
root=args.data_root
args.output_dir.mkdir(parents=True,exist_ok=True)
pan=root/'pan_literature_20261209'/'results'
raw=root/'clinical_reanalysis'/'raw'
clinical=pd.read_csv(root/'review_20261204/clinical/pretreatment_three_patient_scores.tsv',sep='\t')
member=pd.read_csv(pan/'oa_compendium_membership.tsv',sep='\t')
cores=pd.read_csv(pan/'pruning_strict_by_fold.tsv',sep='\t').query('held_out_cancer=="Melanoma"').set_index('signature')
published=pd.read_csv(pan/'r3m4_same_cancer_pruning_clinical.tsv',sep='\t')
rows=[]
patient_scores=[]
for name,file in [('Gide','Melanoma-PRJEB23709.expression.tsv'),('Riaz','Melanoma-GSE91061.expression.tsv'),('Hugo','Melanoma-GSE78220.expression.tsv'),('Liu','mel_dfci_2019_data_mrna_seq_tpm.txt')]:
    meta=clinical[(clinical.study==name)&(clinical.timepoint=='PRE')].reset_index(drop=True)
    d=pd.read_csv(raw/file,sep='\t',low_memory=False)
    d=d.set_index('Hugo_Symbol' if name=='Liu' else 'GENE_SYMBOL')
    keys=[k.split('|') for k in meta.sample_keys]
    d=d.loc[:,[s for v in keys for s in v]]
    groups=d.groupby(level=0).mean()
    y=meta.response_class.to_numpy()
    xy=np.column_stack([groups.loc[:,k].mean(axis=1) for k in keys])
    assert len(meta.patient.unique())==len(meta) and np.nanmin(xy)>=0
    # Same published mean-z rule, applied within the reconciled pretreatment patient set.
    x=np.log2(1+xy) if np.nanmax(xy)>50 else xy
    x=np.nan_to_num(x)
    sd=x.std(axis=1,ddof=1,keepdims=True)
    zz=np.divide(x-x.mean(axis=1,keepdims=True),sd,out=np.zeros_like(x),where=sd>1e-12)
    pub=published[published.cohort==name+' (SKCM)']
    for _,r in pub.iterrows():
        genes=member.loc[member.signature.eq(r.signature),'gene'].unique()
        keep=cores.loc[r.signature,'kept_genes'].split(';')
        def score(gl):return zz[groups.index.isin(gl)].mean(axis=0)
        a,b=score(genes),score(keep)
        patient_scores.extend([name,r.signature,p,k,int(yv),float(oa),float(ob)] for p,k,yv,oa,ob in zip(meta.patient,meta.sample_keys,y,a,b))
        lhs,rhs=roc_auc_score(y,a),roc_auc_score(y,b)
        # Paired, patient-stratified bootstrap, with the evaluated scores fixed.
        pos=np.where(y==1)[0]; neg=np.where(y==0)[0];rng=np.random.default_rng(12011)
        ix=np.hstack([rng.choice(pos,(3000,len(pos))),rng.choice(neg,(3000,len(neg)))])
        def boot_auc(v):
            rr=rankdata(v[ix],axis=1)[:,:len(pos)].sum(axis=1)
            return (rr-len(pos)*(len(pos)+1)/2)/(len(pos)*len(neg))
        ci=np.quantile(boot_auc(b)-boot_auc(a),[.025,.975])
        rows.append([name,r.signature,r.n,len(y),sum(y),sum(groups.index.isin(genes)),sum(groups.index.isin(keep)),r.auc_orig,r.auc_pruned,r.delta_auc,lhs,rhs,rhs-lhs,*ci])
result=pd.DataFrame(rows,columns=['cohort','signature','published_n','reconciled_n','responders','mapped_original','mapped_core','reported_auc_orig','reported_auc_core','reported_delta','reconciled_auc_orig','reconciled_auc_core','reconciled_delta','paired_boot_lo','paired_boot_hi'])
result.to_csv(args.output_dir/'melanoma_sensitivity.csv',index=False,encoding='utf-8-sig')
pd.DataFrame(patient_scores,columns=['cohort','signature','patient','sample_keys','response','original_score','core_score']).to_csv(args.output_dir/'melanoma_pruning_patient_scores.tsv',sep='\t',index=False)
print(result[['cohort','signature','reconciled_n','reconciled_delta']].to_string(index=False))
