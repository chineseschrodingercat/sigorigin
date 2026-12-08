"""Identify original studies in the colorectal atlas with paired, non-enriched normal/tumor tissue."""
from pathlib import Path
import json
import numpy as np,pandas as pd,h5py,fsspec
from czi_labels import decode

r=Path(__file__).resolve().parent
u=json.loads((r/'crc_full_collection.json').read_text(encoding='utf8'))['datasets'][0]['assets'][0]['url']
cols=['donor_id','study_id','sample_id','sample_type','cell_type_middle_crc_atlas','enrichment_cell_types','matrix_type','study_pmid','study_doi','tissue','GEO_sample_accession']
def metadata():
    cache=r/'crc_45_studies_metadata.parquet'
    if cache.exists():return pd.read_parquet(cache)
    with fsspec.open(u,block_size=2*1024**2,cache_type='blockcache',mode='rb').open() as f,h5py.File(f) as h:
        d=pd.DataFrame({k:decode(h['obs'][k]) for k in cols})
        print(h['raw']['X'].attrs.items(),list(h['raw']['var']),flush=True)
    d.to_parquet(cache)
    return d

if __name__=='__main__':
    d=metadata()
    print('enrichment',d.enrichment_cell_types.value_counts(dropna=False).to_dict(),'matrix',d.matrix_type.value_counts(dropna=False).to_dict())
    g=d.groupby(['study_id','donor_id','sample_type','sample_id','enrichment_cell_types','matrix_type','study_pmid','study_doi','tissue','GEO_sample_accession'],dropna=False,observed=True)
    count=g.size().rename('n_cells').to_frame()
    for k,labels in [('neut',['Neutrophil']),('mmd',['Monocyte','Macrophage','Dendritic cell'])]:
        kept=d[d.cell_type_middle_crc_atlas.isin(labels)]
        count[k]=kept.groupby(g.keys,dropna=False,observed=True).size()
    count=count.fillna({'neut':0,'mmd':0}).reset_index()
    count.to_csv(r/'CRC_atlas_all_sample_coverage.tsv',sep='\t',index=False)
    for strict in [True,False]:
        c=count
        if strict:c=c.loc[c.enrichment_cell_types.eq('naive')&c.matrix_type.eq('raw counts')]
        p=c[c.sample_type.isin(['blood','normal','tumor'])].groupby(['study_id','donor_id','sample_type'],observed=True)[['mmd','neut','n_cells']].sum().unstack('sample_type').fillna(0)
        for a,b in [('blood','tumor'),('normal','tumor')]:
            for m in [10,25,50]:
                ok=(p[[('neut',a),('mmd',a),('neut',b),('mmd',b)]].min(axis=1)>=m)
                n=ok[ok].groupby(level='study_id',observed=True).size()
                print(strict,a,m,n.to_dict(),flush=True)
