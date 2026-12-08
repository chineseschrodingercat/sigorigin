"""Check cross-file identities, area denominators, patient aggregation and raw input digests."""
import zipfile,hashlib,json,sys
import h5py
import numpy as np
import pandas as pd
from fetch import RAW,PANEL,SAMPLES
from pathlib import Path
from importlib.metadata import version
res=RAW.parent/'results'
checks={}
def read(name):return pd.read_csv(res/(name+'.tsv'),sep='\t')
z=zipfile.ZipFile(RAW/'Nanostring_GeoMx.zip')
name='geomx_exp2_target_Data_norm.RDS'
with z.open('Nanostring_GeoMx/exp2/r_object/'+name) as m,(RAW/name).open('rb') as f:
    assert hashlib.file_digest(m,'sha256').digest()==hashlib.file_digest(f,'sha256').digest()
checks['geomx_r_object_matches_published_zip']=True
v=read('visium_8um_counts_by_group')
lib=v.groupby('patient').library.sum();gene=v.groupby('patient')[PANEL].sum()
for patient,gsm in SAMPLES.items():
    with h5py.File(RAW/f'{gsm}_{patient}_filtered_feature_bc_matrix.h5') as f:
        m=f['matrix']
        ids=m['features/name'].asstr()[:]
        totals=np.zeros(len(ids),dtype='float64')
        data=m['data']
        idx=m['indices']
        for off in range(0,len(data),2_000_000):
            sl=slice(off,off+2_000_000)
            totals+=np.bincount(idx[sl],weights=data[sl],minlength=len(ids))
        assert totals.sum()==lib.loc[patient]
        assert (pd.Series(totals,index=ids)[PANEL].to_numpy()==gene.loc[patient].to_numpy()).all()
        assert (gene.loc[patient]>0).all()
checks['visium_counts_match_independent_gene_axis_histograms']=True
checks['visium_total_panel_umis']=int(gene.to_numpy().sum())
d=read('geomx_gene_region');g=read('geomx_regions')
pvt=d.pivot(index='dcc',columns='gene',values='rna_counts').loc[g.dcc,PANEL]
det=pvt.to_numpy()>g.LOQ.to_numpy()[:,None]
assert np.array_equal(det.sum(axis=1),g.detected_genes) and np.array_equal(pvt.sum(axis=1),g.panel_counts)
h=g[g['mask']=='PanCK+'];assert len(h)==94 and (h.detected_genes==15).sum()==32
checks['geomx_regions_positive_for_all15']=int((h.detected_genes==15).sum())
c=read('codex_crc_core_lineages')
for (q,r),t in c.groupby(['ISG15_quantile','reg']):
    assert t.lineage_high.sum()==t.all_high.iloc[0] and t.lineage_cells.sum()==t.all_cells.iloc[0]
t=c[c.ISG15_quantile.eq(.9)].groupby('reg').first()
assert t.all_cells.sum()==307382 and len(t)==21 and t.patient.nunique()==14
checks['codex_all_cells']=int(t.all_cells.sum())
neg=read('cosmx_wtx_negative_controls')
w=read('cosmx_wtx_summary').set_index('group').loc['all assigned']
assert w.cells==493834 and np.isclose(w.nCount_RNA,829810448,rtol=0,atol=0) and neg.assigned_gene_count.sum()==w.panel15
checks['cosmx_total_assigned_panel_counts']=int(w.panel15)
checks['cosmx_negative_probe_mean_exceeds_targets']=list(neg.loc[neg.mean_negative_probe_count>neg.assigned_gene_count].iloc[:,0])
t=read('tissue_ihc').query("Cancer=='colorectal cancer'")
assert set(t.loc[~t.has_IHC_record,'Gene name'])=={'PARP9'}
checks['ihc_crc_targets_with_records']=int(t.has_IHC_record.sum())
checks['software']={k:version(k) for k in ['numpy','pandas','scipy','h5py','pyarrow','requests']}
checks['python']=sys.version
(res/'verification.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
print(checks)
