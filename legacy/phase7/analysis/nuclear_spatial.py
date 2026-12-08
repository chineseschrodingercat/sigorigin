"""Regenerate four-probe patient spatial shares using nuclear-overlap transcript calls."""
from pathlib import Path
import argparse,sys
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pyarrow.compute as pc
import pyarrow as pa
root=Path(__file__).resolve().parents[2];home=root/'phase7';out=home/'results';inp=home/'inputs'
panel=['MX1','ISG15','IFIT3','IFIT2']
def region_cells(region,selection,author,pred,sp,xb,paths):
 source,=[p for p in paths if (p.parent if p.suffix=='.h5' else p.parent.parent).name==region]
 raw,_=sp.read_small(source);frames=[]
 for sample,_,_,_,f in sp.tissue_splits(source,raw,'CRC'):
  if sample not in set(selection.sample_id):continue
  f=f.loc[(f.depth>=5)&np.isfinite(f.x_centroid)&np.isfinite(f.y_centroid)]
  labels=author.reindex(f.index);pr=pred[pred['sample']==sample].set_index('cell_id').reindex(f.index)
  assert pr.highest_class.notna().all()
  data=pd.DataFrame({'patient':selection.set_index('sample_id').at[sample,'bd_patient'],'sample':sample,'author_epi':labels.isin(xb.EPITHELIUM),'author_neut':labels.eq('Neutrophil').fillna(False),'ref_epi':pr.highest_class.eq('E')&pr.model_score.ge(.8),'ref_neut':pr.highest_class.eq('N')&pr.model_score.ge(.8)},index=f.index)
  for g in panel:data['matrix_'+g]=f[g].values
  frames.append(data)
 b=pd.concat(frames);assert b.index.is_unique
 return b
def extract(region,source,b, verify_only=False):
 f=pq.ParquetFile(source);arr=np.zeros((2,len(b),len(panel)),dtype=np.int32)
 for batch in f.iter_batches(batch_size=262144,columns=['cell_id','feature_name','overlaps_nucleus','qv']):
  tab=pa.Table.from_batches([batch])
  keep=pc.and_(pc.is_in(tab['feature_name'],value_set=pa.array(panel,type=tab['feature_name'].type)),pc.greater_equal(tab['qv'],20))
  subset=tab.filter(keep).to_pandas()
  ids=b.index.get_indexer(subset.cell_id);good=ids>=0
  idx=pd.Index(panel).get_indexer(subset.feature_name)[good]; nuc=subset.overlaps_nucleus.to_numpy()[good].astype(int)
  assert set(np.unique(nuc))<=set([0,1])
  np.add.at(arr,(nuc,ids[good],idx),1)
 original=b[['matrix_'+g for g in panel]].to_numpy()
 assert np.array_equal(arr.sum(0),original),(region,np.abs(arr.sum(0)-original).sum(axis=0))
 if verify_only:
  expected=b[['nuclear_'+g for g in panel]].to_numpy()
  assert np.array_equal(expected,arr[1]),region
  return
 for j,g in enumerate(panel):b['nuclear_'+g]=arr[1,:,j]
 f=inp/'nuclear_cells';f.mkdir(exist_ok=True)
 b.reset_index(names='cell_id').to_parquet(f/(region+'.parquet'),index=False)
def summarize():
 frames=[pd.read_parquet(p) for p in (inp/'nuclear_cells').glob('*.parquet')]; d=pd.concat(frames)
 rows=[]
 for (pt,sample),q in d.groupby(['patient','sample']):
  for scope,tag in [('all','matrix_'),('nuclear','nuclear_')]:
   for g in panel+['four_probes']:
    counts=q[tag+g] if g!='four_probes' else q[[tag+x for x in panel]].sum(axis=1)
    masks={'dual_epithelium':q.author_epi&q.ref_epi,'author_epithelium':q.author_epi,'dual_neutrophil':q.author_neut&q.ref_neut,'author_neutrophil':q.author_neut,'either_neutrophil':q.author_neut|q.ref_neut}
    for name,m in masks.items():rows.append((pt,sample,scope,g,name,len(q),int(counts.sum()),int(counts[m].sum()),float(counts[m].sum()/counts.sum()) if counts.sum() else np.nan))
 t=pd.DataFrame(rows,columns='patient sample compartment probe assignment cells total molecules share'.split())
 t.to_csv(out/'nuclear_spatial_shares.tsv',sep='\t',index=False)
 print(t.query("probe=='four_probes'").groupby(['compartment','assignment']).share.median())
if __name__=='__main__':
 arg=argparse.ArgumentParser();arg.add_argument('--extract',action='store_true');arg.add_argument('--verify-raw',action='store_true');opts=arg.parse_args()
 if opts.verify_raw:
  regions=sorted((inp/'nuclear_cells').glob('*.parquet'));assert len(regions)==8
  for p in regions:
   extract(p.stem,inp/'xenium_raw'/p.name,pd.read_parquet(p).set_index('cell_id'),verify_only=True)
   print('Verified raw molecules',p.stem,flush=True)
 if opts.extract:
  sys.path.insert(0,str(root/'phase3/score_bridge'));import xenium_bridge as xb
  sp=xb.spatial;sel=xb.eligible_regions();author=sp.crc_annotations()
  pred=pd.read_parquet(xb.PHASE1/'spatial_reference_calls.parquet').query("cohort=='CRC'")
  paths=[*sp.RAW.joinpath('CRC').rglob('*cell_feature_matrix.h5'),*sp.RAW.joinpath('CRC').rglob('matrix.mtx.gz')]
  for region,selection in sel.groupby('region'):
   src=inp/'xenium_raw'/(region+'.parquet')
   if not src.is_file() or (inp/'nuclear_cells'/(region+'.parquet')).exists():continue
   b=region_cells(region,selection,author,pred,sp,xb,paths);extract(region,src,b);print(region,len(b),flush=True)
 summarize()
