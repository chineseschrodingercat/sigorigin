import sys, time, numpy as np, pandas as pd
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
from gsva_np import gsva
from scipy.stats import spearmanr, pearsonr
from paths import INPUTS, OUT
B=str(INPUTS)+'/'
M=pd.read_csv(B+'IM210_blinded_linear_TPM_298.tsv.gz',sep='\t',index_col=0)
print(M.shape, M.index.duplicated().sum(), float(M.values.min()), float(M.values.max()))
print('col sums', M.sum().describe().round(1).to_dict())
fx=pd.read_csv(B+'fixed_bulk_scores.tsv',sep='\t').set_index('blind')
X=np.log2(1+M.values)
nonconst=(X.max(1)>X.min(1)).sum(); print('nonconstant genes',nonconst)
P15='IFIT1 MX1 HERC5 IFI6 ISG15 IFIT3 RSAD2 GBP1 IFIT2 XAF1 PARP9 UBE2L6 IRF7 PARP14 APOL6'.split()
P6='IDO1 CXCL10 CXCL9 HLA-DRA STAT1 IFNG'.split()
t=time.time()
r,G=gsva(X,M.index.values,{'NeutIFN15':P15,'IFNg6':P6},chunk=128)
print('time',time.time()-t,'genes',G)
s=pd.DataFrame({k:v for k,v in r.items()},index=M.columns)
j=s.join(fx,rsuffix='_ref')
for k in ['NeutIFN15','IFNg6']:
    print(k, pearsonr(j[k],j[k+'_ref'])[0], np.abs(j[k]-j[k+'_ref']).max())
from sklearn.metrics import roc_auc_score
print('AUC',roc_auc_score(j.response,j.NeutIFN15),roc_auc_score(j.response,j.IFNg6))
s.to_csv(OUT/'gsva_check_scores.tsv',sep='\t')
