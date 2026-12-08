from extra_rank import rank_groups
from fetch_atlas import D
import pandas as pd
a=pd.read_csv(D/'melanoma_BT_lineage_pseudobulk.tsv.gz',sep='\t',index_col=0)
c=['Malignant','Neutrophil','Myeloid','T/NK','B/plasma','Endothelial','Stromal','Conflicting','Unassigned']
keys=[x.split('__',1) for x in a.columns]
records=[]
for p in sorted(set(k[0] for k in keys)):
    select=[f'{p}__{k}' for k in c]
    m=a.reindex(columns=select,fill_value=0).T
    records.append(rank_groups(m.values,a.index,c).assign(patient=p))
x=pd.concat(records);x.to_csv(D/'melanoma_BT_marker_rank.tsv',sep='\t',index=False)
print('median captured malignant score share',x[x.lineage.eq('Malignant')].fraction.median())
