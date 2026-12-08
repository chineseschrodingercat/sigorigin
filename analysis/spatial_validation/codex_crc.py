"""Locate relative ISG15 protein staining in the Matusiak CRC CODEX cores."""
import h5py
import numpy as np
import pandas as pd
from fetch import RAW
OUT = RAW.parent/'results'

def category(obs,name):
    return obs['__categories/'+name].asstr()[:][obs[name][:]]

def run():
    path=RAW/'CODEX_AnnData_combined_expression_and_metadata.h5ad'
    with h5py.File(path) as h5:
        obs=h5['obs']
        markers=list(h5['var/_index'].asstr()[:])
        data=pd.DataFrame({'tissue':category(obs,'sample'),'reg':category(obs,'region_num'),'cell_type':category(obs,'cell_type')})
        for marker in ['ISG15','PanCK','EpCAM','CD15','CD45']:
            data[marker]=h5['X'][:,markers.index(marker)]
    data['tissue']=data.tissue.str.lower()
    regions=pd.read_csv(RAW/'tissue_region_meta_data_CODEX_spatial_MAC_Map.csv')
    clinical=pd.read_excel(RAW/'sample_clinical_data_Spatial_Mac_Map.xlsx')
    clinical=clinical.loc[clinical.tissue.eq('colon')].copy()
    clinical['reg']=clinical.reg.map(lambda num:f'reg{num:03}')
    eligible=regions.loc[regions.tissue.eq('colon')&regions.type.isin(['CT','IF'])].copy()
    verified=eligible.merge(clinical[['reg','patient_number','region']],on='reg',validate='one_to_one',suffixes=('','_clinical'))
    assert (verified.patient_number==verified.patient_number_clinical).all() and verified.region.isin(['CT','IF']).all()
    verified.to_csv(OUT/'codex_crc_region_keys.tsv',sep='\t',index=False)
    data=data.merge(eligible,on=['tissue','reg'],validate='many_to_one')
    assert data.ISG15.notna().all() and data.groupby('reg').patient_number.nunique().eq(1).all()
    data['lineage']=np.select([
        data.cell_type.isin(['Epi','CA9_Epi']),data.cell_type.eq('Neutro'),
        data.cell_type.str.endswith('_MACs')|data.cell_type.isin(['DCs','MastCells'])],
        ['epithelial','neutrophil','other myeloid'],default='other')
    records=[]
    masks=[]
    for region,cells in data.groupby('reg'):
        for quantile in [.80,.90,.95]:
            threshold=cells.ISG15.quantile(quantile)
            bright=cells.ISG15.ge(threshold)
            for lineage,subset in cells.groupby('lineage'):
                records.append([cells.patient_number.iloc[0],region,quantile,lineage,threshold,len(cells),bright.sum(),len(subset),subset.ISG15.ge(threshold).sum(),subset.ISG15.median()])
            # Orthogonal marker-only bright-cell gate: the cutoffs are within-core percentiles.
            panck=cells.PanCK.ge(cells.PanCK.quantile(.75)) & cells.EpCAM.ge(cells.EpCAM.quantile(.50))
            neut=cells.CD15.ge(cells.CD15.quantile(.90)) & cells.CD45.ge(cells.CD45.quantile(.50))
            for label,gate in [('PanCK upper quartile and EpCAM above median',panck),('CD15 upper decile and CD45 above median',neut)]:
                masks.append([cells.patient_number.iloc[0],region,quantile,label,len(cells),bright.sum(),gate.sum(),(bright&gate).sum()])
    names=['patient','reg','ISG15_quantile','lineage','ISG15_threshold','all_cells','all_high','lineage_cells','lineage_high','median_ISG15_z']
    core=pd.DataFrame(records,columns=names);core.to_csv(OUT/'codex_crc_core_lineages.tsv',sep='\t',index=False)
    patient=core.groupby(['patient','ISG15_quantile','lineage'])[['all_cells','all_high','lineage_cells','lineage_high']].sum().reset_index()
    patient['lineage_share_high']=patient.lineage_high/patient.all_high
    patient['lineage_share_all']=patient.lineage_cells/patient.all_cells
    patient['high_within_lineage']=patient.lineage_high/patient.lineage_cells
    patient.to_csv(OUT/'codex_crc_patients.tsv',sep='\t',index=False)
    mt=pd.DataFrame(masks,columns=['patient','reg','ISG15_quantile','phenotype','all_cells','all_high','phenotype_cells','phenotype_high'])
    mt.to_csv(OUT/'codex_crc_marker_gates.tsv',sep='\t',index=False)
    print(len(data),len(eligible),eligible.patient_number.nunique())
    print(patient.query('ISG15_quantile==.9').groupby('lineage')[['lineage_share_high','lineage_share_all','high_within_lineage']].median())
if __name__=='__main__':run()
