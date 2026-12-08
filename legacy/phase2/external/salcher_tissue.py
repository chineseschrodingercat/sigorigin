"""Inspect the newly recruited Innsbruck matched lung pairs, reading only their contiguous original rows."""
from pathlib import Path
import json
import fsspec,h5py,numpy as np,pandas as pd
from scipy.sparse import csr_matrix

root=Path(__file__).resolve().parent
u=json.loads((root/'salcher_collection.json').read_text())['datasets'][0]['assets'][0]['url']
d=pd.read_csv(root/'salcher_original_labels.csv.gz',index_col='row');ix=d.index.to_numpy()
assert d.study.eq('UKIM-V').all() and np.diff(ix).min()==np.diff(ix).max()==1
genes='IFIT1 MX1 HERC5 IFI6 ISG15 IFIT3 RSAD2 GBP1 IFIT2 XAF1 PARP9 UBE2L6 IRF7 PARP14 APOL6'.split()
with fsspec.open(u,block_size=4*1024**2,cache_type='blockcache',mode='rb').open() as f,h5py.File(f,'r') as h:
    annotation=h['raw']['var']['feature_name']
    g=annotation['categories'].asstr()[()][annotation['codes'][()]] if isinstance(annotation,h5py.Group) else annotation.asstr()[()]
    assert all(np.sum(g==x)==1 for x in genes),[(x,np.sum(g==x)) for x in genes]
    m=h['raw']['X'];ip=m['indptr'][ix[0]:ix[-1]+2]; lo,hi=ip[0],ip[-1]
    vals=m['data'][lo:hi];ii=m['indices'][lo:hi];X=csr_matrix((vals,ii,ip-lo),shape=(len(ix),len(g)))
    assert np.all(vals>=0) and np.equal(vals,np.round(vals)).all()
    targeted=X[:,[np.flatnonzero(g==s)[0] for s in genes]].toarray().astype('int64');depth=np.asarray(X.sum(axis=1)).ravel()
assert (depth>0).all()
d=d.reset_index();d['overlap_umi']=depth;assert not d.donor_id.isna().any()
d['lineage']=d.ann_coarse.replace({'Neutrophils':'Neu','Macrophage/Monocyte':'MMD','cDC':'MMD','pDC':'MMD'})
row=[]
for (patient,origin),v in d.groupby(['donor_id','origin']):
    soft=v.index.to_numpy();all_target=int(targeted[soft,:].sum());ref=int(depth[soft].sum())
    for lineage,ids in [('all',soft)]+[(label,lv.index.to_numpy()) for label,lv in v.groupby('lineage')]:
        t=targeted[ids,:].sum(0);deps=float(depth[ids].sum());row.append({'patient':patient,'origin':origin,'lineage':lineage,'n_cells':len(ids),'sum_intersection_umi':deps,'sum_author_total_counts':v.loc[ids,'total_counts'].sum(),'fraction_IFN15_UMI':float(t.sum()/all_target),'fraction_all_UMI_intersection':deps/ref,'target_umi':int(t.sum()),'IFN15':float(np.mean(np.log2(1+1e6*t/deps))),**dict(zip(genes,t))})
out=pd.DataFrame(row);out.to_csv(root/'Salcher_new_NSCLC_source_by_tissue.tsv',sep='\t',index=False)
nu=out[out.lineage.eq('Neu')];md=out[out.lineage.eq('MMD')];pairs=nu.pivot(index='patient',columns='origin',values=['n_cells','fraction_IFN15_UMI','fraction_all_UMI_intersection']);pairs.columns=['_'.join(c) for c in pairs.columns];pairs=pairs.join(md.pivot(index='patient',columns='origin',values='n_cells').add_prefix('mmd_'));pairs['delta_tumor_minus_adjacent']=pairs.fraction_IFN15_UMI_tumor_primary-pairs.fraction_IFN15_UMI_normal_adjacent;pairs.to_csv(root/'Salcher_tumor_adjacent_pairs.csv')
audit={'asset':u,'study':'UKIM-V','all_cells':len(d),'donors':int(d.donor_id.nunique()),'sorted_cell_row_start':int(ix[0]),'sorted_cell_row_stop_inclusive':int(ix[-1]),'raw_nnz':len(vals),'all_values_nonnegative_integer':True,'all_target_genes':len(genes),'integer_row_sum_equals_obs_total_counts':int((depth==d.total_counts.to_numpy()).sum()),'median_ratio_raw_intersection_umi_to_original':float(np.median(depth/d.total_counts))}
(root/'Salcher_data_audit.json').write_text(json.dumps(audit,indent=2),encoding='utf8');print(audit,flush=True);print(pairs.to_string(),flush=True)
