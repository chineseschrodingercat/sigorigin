"""Match author-identified malignant cells to pretreatment melanoma tumor counts by barcode, sample, donor and time point."""
import numpy as np
import pandas as pd
from marker_attribution import D,PANEL,MARKERS
all_cells=pd.read_csv(D/'melanoma_counts_metadata.tsv.gz',sep='\t',index_col=0)
malignant=pd.read_csv(D/'melanoma_malignant_metadata.tsv.gz',sep='\t',index_col=0)
assert all_cells.index.is_unique and malignant.index.is_unique
assert malignant.index.isin(all_cells.index).all()
matched=all_cells.loc[malignant.index]
for x,y in [('orig.ident','sample_ID'),('GC number','patient_ID'),('BT/OT','Timepoint')]:
    assert np.array_equal(matched[x].values,malignant[y].values)
assert np.array_equal(matched[PANEL].values,malignant[PANEL].values)
rows=[]
for timepoint,cohort in all_cells.groupby('BT/OT'):
    known=cohort.index.isin(malignant.index)
    sets={key:[g for g in gs if g in cohort] for key,gs in MARKERS.items() if key!='Epithelial'}
    assert set(MARKERS['Neutrophil'])-set(sets['Neutrophil'])=={'CEACAM8'}
    count=np.column_stack([cohort[gs].gt(0).sum(axis=1) for gs in sets.values()])
    for cutoff in (2,3):
        gate=count>=cutoff
        gate[gate[:,0],list(sets).index('Myeloid')]=False
        k=gate.sum(axis=1)
        labels=np.where(known,'Malignant',np.where(k==1,np.array(list(sets))[gate.argmax(axis=1)],np.where(k==0,'Unassigned','Conflicting')))
        if timepoint=='BT' and cutoff==2:
            pd.DataFrame({'barcode':cohort.index,'patient':cohort['GC number'].values,'lineage':labels}).to_csv(D/'melanoma_BT_lineage_assignments.tsv.gz',sep='\t',index=False)
        obs=cohort.rename(columns={'GC number':'patient','orig.ident':'sample'}).assign(lineage=labels,n_cells=1)
        g=obs.groupby(['patient','sample','lineage'],as_index=False)[PANEL+['n_cells']].sum()
        rows.append(g.assign(marker_min=cutoff,timepoint=timepoint))
all_out=pd.concat(rows,ignore_index=True)
all_out.to_csv(D/'melanoma_gene_counts.tsv',sep='\t',index=False)
g=all_out.groupby(['timepoint','marker_min','patient','lineage'])[PANEL+['n_cells']].sum()
index=[]
for (tp,cut,pat),_ in g.groupby(level=['timepoint','marker_min','patient']):
    index.extend((tp,cut,pat,cl) for cl in ['Malignant','Neutrophil','Myeloid','T/NK','B/plasma','Endothelial','Stromal','Conflicting','Unassigned'])
g=g.reindex(pd.MultiIndex.from_tuples(index,names=g.index.names),fill_value=0).reset_index()
g['panel_umi']=g[PANEL].sum(axis=1)
g['share']=g.panel_umi/g.groupby(['timepoint','marker_min','patient']).panel_umi.transform('sum')
g.to_csv(D/'melanoma_patient_fractions.tsv',sep='\t',index=False)
b=g.query('timepoint=="BT" and marker_min==2')
print(b.groupby('lineage').agg(cells=('n_cells','sum'),median=('share','median'),positive_patients=('n_cells',lambda x:(x>0).sum())).round(4))
print('patients',b.patient.nunique(),'cells',b.n_cells.sum(),'panel_umi',b.panel_umi.sum(),'all15',(b.groupby('patient')[PANEL].sum()>0).all(axis=1).sum())
print(b.loc[b.groupby('patient').share.idxmax(),'lineage'].value_counts().to_dict())
