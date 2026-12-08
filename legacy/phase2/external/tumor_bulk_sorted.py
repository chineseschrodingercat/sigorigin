"""Real dissociated viable-tissue and matched FACS aliquots, one biopsy per patient."""
from pathlib import Path
import re
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

root = Path(__file__).resolve().parent
inputs = root/'tumor_bulk_sources'
genes = 'IFIT1 MX1 HERC5 IFI6 ISG15 IFIT3 RSAD2 GBP1 IFIT2 XAF1 PARP9 UBE2L6 IRF7 PARP14 APOL6'.split()
parts = ['Live','Myeloid','tumor_epcam','Tcell','Treg']
matrix = {}
for key in parts:
    path, = inputs.glob('GSE184398_pancan_all_pc_genes_'+key+'_TPM_*')
    raw = pd.read_csv(path,sep='\t',index_col=0)
    panel = raw.loc[genes]
    assert list(panel.index)==genes and (panel.to_numpy()>=0).all() and np.isfinite(panel.values).all()
    assert raw.columns.is_unique
    matrix[key] = np.log2(1+panel).mean(axis=0)
clinical = pd.read_excel(next(inputs.glob('*mmc1.xlsx')),sheet_name='Pancan_clinical_data').set_index('Sample')
wide=pd.concat(matrix,axis=1).join(clinical[['indication','Histology','Tumor type','Extraction Site']])
assert len(wide)==260
parsed=wide.index.to_series().str.extract(r'^(IPI[A-Z]+\d+)\.T(\d+)$')
assert not parsed.isna().any().any()
wide['patient']=parsed[0]
wide['lesion_number']=parsed[1].astype(int)
wide=wide.sort_values(['patient','lesion_number'])
wide.index.name='sample'
wide.to_csv(root/'UCSF_bulk_all_specimen_IFN15.tsv',sep='\t')
rows=[]
locals_by_cancer=[]
rng=np.random.default_rng(20261122)
def analyze(frame,analysis,sorts):
    frame = frame.copy()
    assert frame.patient.is_unique and len(frame)>5
    frame.to_csv(root/('UCSF_'+analysis+'_patient_IFN15.tsv'),sep='\t')
    n_cancer=frame.indication.value_counts()
    for typ,d in frame.groupby('indication'):
        if len(d)<10: continue
        for s in sorts:
            r,p=spearmanr(d.Live,d[s])
            locals_by_cancer.append({'analysis':analysis,'cancer':typ,'n':len(d),'sort':s,'rho':r,'p':p})
    for s in sorts:
        obs,p=spearmanr(frame.Live,frame[s])
        x=frame.loc[frame.indication.isin(n_cancer[n_cancer>=2].index),['Live',s,'indication']].copy()
        x=x.sort_values('indication')
        x[['Live',s]]=x.groupby('indication')[['Live',s]].rank(pct=True,method='average')
        x[['Live',s]]-=x.groupby('indication')[['Live',s]].transform('mean')
        a=x.Live.to_numpy()
        b=x[s].to_numpy()
        scale=np.sqrt(np.sum(a*a)*np.sum(b*b))
        strat=(a@b)/scale
        sets=[i for i in x.groupby('indication',sort=False).indices.values()]
        nperm=10000
        shuffled=np.empty((nperm,len(b)),float)
        for index in sets:
            perm=np.argsort(rng.random((nperm,len(index))),axis=1)
            shuffled[:,index]=b[index][perm]
        null=(shuffled@a)/scale
        pstrat=(1+np.count_nonzero(np.abs(null)>=abs(strat)-1e-12))/(nperm+1)
        rows.append(dict(analysis=analysis,comparison=s,n=len(frame),rho_all=obs,p_all=p,
                         n_within_cancer=len(x),n_cancer_with_two_or_more=len(sets),
                         within_cancer_centered_percentile_rank_correlation=strat,
                         within_cancer_10000_permutation_p=pstrat))

triple=wide.dropna(subset=parts[:3])
five=wide.dropna(subset=parts)
assert triple.indication.notna().all() and five.indication.notna().all()
strict=triple.loc[triple['Extraction Site'].notna() & ~triple['Extraction Site'].str.contains('brain|frontal lobe',case=False,na=False)
                  & triple.indication.ne('GBM')]
analyze(triple.drop_duplicates('patient'),'three_gates',parts[1:3])
analyze(five.drop_duplicates('patient'),'five_gates',parts[1:])
analyze(strict.drop_duplicates('patient'),'known_extracranial_three_gates',parts[1:3])
out=pd.DataFrame(rows)
out.to_csv(root/'UCSF_matched_bulk_associations.tsv',sep='\t',index=False)
pd.DataFrame(locals_by_cancer).to_csv(root/'UCSF_matched_bulk_per_cancer.tsv',sep='\t',index=False)
print(out.to_string(index=False))
