"""Direct, non-imputed DIA measurements from three CRC patients and tissue punches."""
from pathlib import Path
import math
import numpy as np
import pandas as pd
from breast_regions import PANEL, PROBES4, TARGETS, corr

BASE = Path(__file__).resolve().parent
S, O = BASE/'sources', BASE/'results'
d = pd.read_csv(S/'20230404_CRC_report.pg_matrix_DIA.tsv', sep='\t')
m = pd.read_excel(S/'41467_2024_53683_MOESM4_ESM.xlsx', sheet_name='Figure 5d')
bm = pd.read_excel(S/'20230404_FAXP_CRC_Batch_design.tsv',engine='openpyxl')
bm['Region']=bm['Region'].replace({'CC':'C','PC':'C'})
field=['Batch','ID','Patient','Slide','Region','Rep']
joined=m[field].merge(bm[field],on=field,validate='one_to_one')
assert len(joined)==len(m)==131
m=m[m.Included].set_index('SampleName').copy()
assert len(m)==123
raw=d.iloc[:,5:].copy()
raw.columns=[x.split('\\')[-1] for x in raw.columns]
assert set(m.index).issubset(raw.columns) and raw.columns.is_unique
raw=raw[m.index]
assert (raw.min().min()>=0)
ex=np.log2(raw.where(raw>0))
genes=d.Genes.fillna('')
unique_map=genes.str.len().gt(0) & ~genes.str.contains('[;,]')
center=ex[unique_map].median(axis=0)
cov=[]
for g in TARGETS:
    hits=d.index[genes==g]
    chosen=next(iter(sorted(hits,key=lambda j:(-int(ex.loc[j].notna().sum()),j))),None)
    if chosen is None:
        cov.append(dict(gene=g,protein_group='',n_measured=0))
        m[g]=np.nan
    else:
        m[g]=ex.loc[chosen]-center
        cov.append(dict(gene=g,protein_group=d.loc[chosen,'Protein.Group'],n_measured=m[g].notna().sum()))
pd.DataFrame(cov).to_csv(O/'crc_ms_target_coverage.tsv',sep='\t',index=False)
car=(m.Region=='C') & (m.Slide==1)
inc=[g for g in PANEL if m.loc[car,g].notna().any()]
centered=m[TARGETS]-m.loc[car,TARGETS].median()
m['n_IFN']=m[inc].notna().sum(axis=1)
m['IFN15']=centered[inc].mean(axis=1).where(m.n_IFN>=math.ceil(len(inc)/2))
m['MPO_ELANE']=centered[['MPO','ELANE']].mean(axis=1,skipna=False)
if set(PROBES4).issubset(inc):
    m['IFN4']=centered[PROBES4].mean(axis=1).where(m[PROBES4].notna().sum(axis=1)>=2)
else:
    m['IFN4']=np.nan
m[field+['Included','n_IFN','IFN15','IFN4','MPO_ELANE']+TARGETS].to_csv(O/'crc_ms_punches.tsv',sep='\t',index_label='acquisition')
results=[]
for (patient,slide),v in m.groupby(['Patient','Slide']):
    for designation,sub in [('carcinoma',v[v.Region=='C']),('all_histologies',v)]:
        for gene in ['CEACAM8','FCGR3B','MPO','ELANE','MPO_ELANE','PTPRC']:
            for score in ['IFN15','IFN4']:
                rho,n=corr(sub[gene],sub[score])
                results.append(dict(patient=patient,slide=slide,pathology=designation,identity=gene,score=score,
                                    n_total=len(sub),n=n,rho=rho))
res=pd.DataFrame(results)
res.to_csv(O/'crc_ms_within_patient.tsv',sep='\t',index=False)
print('measured',inc,'conventional QC',len(m))
print(res[(res.pathology=='carcinoma') & (res.score=='IFN15') & res.identity.isin(['MPO','ELANE','MPO_ELANE'])].to_string(index=False))
