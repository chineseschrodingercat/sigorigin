"""Quantify patient inclusion and lineage support without evaluating IFN or its relationship to outcome."""
from pathlib import Path
import json
import h5py
import numpy as np
import pandas as pd


out=Path(__file__).resolve().parent
path=out.parents[1]/'lanes'/'cfdna'/'ifn_GSE246613_immune.h5ad'
ranges=[1,5,10,20,30,50]
markers={
    'granulocyte_core':['FCGR3B','CSF3R','CXCR1','CXCR2','CEACAM8'],
    'granulocyte_support':['FPR1','FPR2','VNN2','MME','G0S2','PGLYRP1'],
    'macrophage':['C1QA','C1QB','C1QC','APOE','CD163','CSF1R'],
    'other_lineage':['CD3D','CD3E','TRAC','MS4A1','CD79A','EPCAM','KRT8','KRT18','KRT19'],
    'classical_monocyte':['CD14','FCN1','VCAN','MS4A7','CTSS'],
}
genes=list(dict.fromkeys(g for group in markers.values() for g in group))

with h5py.File(path,'r') as h:
    o=h['obs'];obs={}
    for field in ['treatment','patient_treatment','celltype','subcluster','pCR']:
        obs[field]=pd.Categorical.from_codes(o[field][()],o['__categories'][field].asstr()[()])
    cells=pd.DataFrame(obs);cells['n_genes']=o['n_genes_by_counts'][()];cells['n_umis']=o['total_counts'][()]
    cells=cells[cells.treatment.eq('Base')].copy()
    var=h['var']['_index'].asstr()[()];positions={g:i for i,g in enumerate(var)}
    matrix=h['X']; pointers=matrix['indptr'][()]; counts=np.zeros((len(cells),len(genes)),dtype=np.int16)
    source_rows=cells.index.to_numpy();factor=np.full(len(var),-1,dtype=np.int16)
    factor[[positions[g] for g in genes]]=np.arange(len(genes))
    for start in range(0,len(pointers)-1,3000):
        end=min(start+3000,len(pointers)-1)
        left,right=np.searchsorted(source_rows,[start,end])
        if left==right:continue
        ix=matrix['indices'][pointers[start]:pointers[end]]
        identity=factor[ix];good=identity>=0
        nonzero_positions=np.flatnonzero(good)
        row_local=np.searchsorted(pointers[start+1:end+1]-pointers[start],nonzero_positions,side='right')
        row_global=start+row_local
        is_baseline=np.isin(row_global,source_rows[left:right])
        positions_in_output=np.searchsorted(source_rows,row_global[is_baseline])
        counts[positions_in_output,identity[nonzero_positions[is_baseline]]]=1

presence=pd.DataFrame(counts,index=cells.index,columns=genes)
for label,group in markers.items():cells[label]=presence[group].sum(axis=1)
core=cells.granulocyte_core;support=cells.granulocyte_support
screen=(core+support>=3)&(cells.macrophage<2)&(cells.other_lineage<2)
cells['strict']=(core>=2)&screen;cells['relaxed']=(core>=1)&screen
cells['core_2']=(core>=2);cells['mono_2']=cells.classical_monocyte>=2
cells['mac_2']=cells.macrophage>=2

patients=cells.groupby('patient_treatment',observed=True).agg(n_cells=('treatment','size'),pCR=('pCR','first'),strict=('strict','sum'),relaxed=('relaxed','sum'))
assert (cells.groupby('patient_treatment',observed=True).pCR.nunique()==1).all()
records=[]
for rule in ['strict','relaxed']:
    for cutoff in ranges:
        eligible=patients[patients[rule]>=cutoff]
        records.append({'rule':rule,'minimum_marked_cells':cutoff,'total_patients':len(eligible),'endpoint_R':int(eligible.pCR.eq('R').sum()),'endpoint_NR':int(eligible.pCR.eq('NR').sum())})
eligibility=pd.DataFrame(records)
eligibility.to_csv(out/'pembroRT_pretreatment_thresholds.csv',index=False)
patients.to_csv(out/'pembroRT_pretreatment_patient_counts.csv')

myeloid=cells[cells.celltype.eq('myeloid')].copy();myeloid=myeloid.join(presence)
subsets=myeloid.groupby('subcluster',observed=True).agg(n_cells=('treatment','size'),donors=('patient_treatment','nunique'),strict=('strict','sum'),relaxed=('relaxed','sum'),core_2=('core_2','sum'),mono_2=('mono_2','sum'),mac_2=('mac_2','sum'),median_umi=('n_umis','median'))
subsets=subsets.join(myeloid.groupby('subcluster',observed=True)[genes].mean().add_prefix('fraction_'))
subsets.to_csv(out/'pembroRT_pretreatment_myeloid_support.csv')
info={'all':int(len(cells)),'patients':int(len(patients)),'R':int(patients.pCR.eq('R').sum()),'NR':int(patients.pCR.eq('NR').sum()),'strict':int(cells.strict.sum()),'relaxed':int(cells.relaxed.sum()),'strict_top1_fraction':float(patients.strict.max()/patients.strict.sum()),'strict_top3_fraction':float(patients.strict.nlargest(3).sum()/patients.strict.sum()),'strict_cell_median_umi':float(cells[cells.strict].n_umis.median()),'strict_cell_median_genes':float(cells[cells.strict].n_genes.median()),'immune_major_classes':sorted(cells.celltype.unique().tolist())}
(out/'pembroRT_coverage_summary.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
print(info);print(eligibility.to_string(index=False));print(subsets[['n_cells','strict','core_2','mono_2','mac_2']].to_string())
