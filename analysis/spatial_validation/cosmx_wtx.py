"""Summarize panel molecules in fixed, IFN-independent marker-positive cell masks."""
import pandas as pd
import numpy as np
from fetch import RAW, PANEL

OUT = RAW.parent/'results'
epithelial_markers=['EPCAM','KRT8','KRT18','KRT19','KRT20']
neutrophil_markers=['CEACAM8','CSF3R','CXCR2']
keys=['fov','cell_ID']
negatives=[f'Negative{i}' for i in range(1,51)]
gene_columns=PANEL+epithelial_markers+neutrophil_markers+['PTPRC']+negatives
source=RAW/'S0_exprMat_file.csv.gz'
metadata=pd.read_csv(RAW/'S0_metadata_file.csv.gz',usecols=keys+['nCount_RNA'])
assert not metadata.duplicated(keys).any()
# Preserve all captured, segmented cells, including low-count profiles.
# The vendor's five morphology-channel intensity fields are not labeled by antigen.
# RNA-gated compartments are therefore descriptive marker-positive subsets.
chunks=pd.read_csv(source,usecols=keys+gene_columns,chunksize=6000,dtype='int32')
output=[]
background=[]
assigned_total=0
for n,df in enumerate(chunks):
    raw_sub=df.loc[df.cell_ID.eq(0),PANEL+negatives].sum()
    raw_sub['cell0_rows']=df.cell_ID.eq(0).sum()
    background.append(raw_sub)
    assigned_total+=int(df.cell_ID.gt(0).sum())
    epi=(df[epithelial_markers]>0).sum(axis=1).ge(2)
    neut=df.CEACAM8.gt(0) & (df.CSF3R.gt(0) | df.CXCR2.gt(0))
    guarded=epi & df.PTPRC.eq(0) & ~neut
    masks={'all assigned':df.cell_ID.gt(0),
           'two or more epithelial markers':epi, 'epithelial markers without PTPRC or neutrophil gate':guarded,
           'EPCAM and keratin without PTPRC or neutrophil gate':guarded&df.EPCAM.gt(0),
           'CEACAM8 and CSF3R or CXCR2':neut,
           'neutrophil gate without epithelial gate':neut & ~epi,
           'both epithelial and neutrophil gates':epi & neut}
    # Join by field of view and cell ID; background row 0 is handled separately if present.
    df=df.merge(metadata,on=keys,how='left',validate='one_to_one',sort=False)
    assert df.loc[df.cell_ID>0,'nCount_RNA'].notna().all()
    for label,mask in masks.items():
        mask=mask.to_numpy() & df.cell_ID.gt(0).to_numpy()
        sub=df.loc[mask]
        out=sub.groupby('fov')[PANEL+['nCount_RNA']+negatives].sum()
        out['cells']=sub.groupby('fov').size()
        out['group']=label
        output.append(out.reset_index())
table=pd.concat(output).groupby(['group','fov']).sum().reset_index()
assert table.loc[table.group.eq('all assigned'),'cells'].sum()==len(metadata)==assigned_total
pd.DataFrame(background).sum().rename('sum').to_csv(OUT/'cosmx_wtx_cell0.tsv',sep='\t')
table.to_csv(OUT/'cosmx_wtx_fov_counts.tsv',sep='\t',index=False)
all_groups=table.drop(columns=['fov']).groupby('group').sum()
all_groups['panel15']=all_groups[PANEL].sum(axis=1)
all_groups['other11']=all_groups[[x for x in PANEL if x not in ['MX1','ISG15','IFIT2','IFIT3']]].sum(axis=1)
all_groups['fraction_panel15']=all_groups.panel15/all_groups.loc['all assigned','panel15']
all_groups['fraction_other11']=all_groups.other11/all_groups.loc['all assigned','other11']
all_groups['fraction_library']=all_groups.nCount_RNA/all_groups.loc['all assigned','nCount_RNA']
neg=all_groups.loc['all assigned',negatives].astype('float64')
# A descriptive negative-probe check, reported as such rather than a formal gene-specific LOD.
control=pd.DataFrame({'assigned_gene_count':all_groups.loc['all assigned',PANEL],
                      'mean_negative_probe_count':neg.mean(),'largest_negative_probe_count':neg.max()})
control.to_csv(OUT/'cosmx_wtx_negative_controls.tsv',sep='\t')
all_groups.to_csv(OUT/'cosmx_wtx_summary.tsv',sep='\t')
print(all_groups[['cells','panel15','fraction_panel15','fraction_library']])

