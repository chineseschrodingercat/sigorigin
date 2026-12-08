"""Quantify how much epithelial signal survives exclusion by nearest-cell distance."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
root=Path(__file__).resolve().parents[2]
archive=root/'phase6/inputs/Xenium_neighborhood_cells.parquet'
if archive.is_file() and '--refresh' not in sys.argv:
 all_cells=pd.read_parquet(archive)
else:
 sys.path.insert(0,str(root/'phase3/score_bridge'))
 import xenium_bridge as xb
 sp=xb.spatial
 sel=xb.eligible_regions()
 author=sp.crc_annotations()
 pred=pd.read_parquet(xb.PHASE1/'spatial_reference_calls.parquet').query("cohort=='CRC'")
 paths=[*sp.RAW.joinpath('CRC').rglob('*cell_feature_matrix.h5'),*sp.RAW.joinpath('CRC').rglob('matrix.mtx.gz')]
 fragments=[]
 for region,group in sel.groupby('region'):
  targets=group.set_index('sample_id').bd_patient
  path,=[p for p in paths if (p.parent if p.suffix=='.h5' else p.parent.parent).name==region]
  cell,genes=sp.read_small(path)
  for sample,_,_,_,df in sp.tissue_splits(path,cell,'CRC'):
   if sample not in targets:continue
   f=df.loc[df.depth.ge(5)&np.isfinite(df.x_centroid)&np.isfinite(df.y_centroid)]
   lab=author.reindex(f.index).astype('string').fillna('Unlinked')
   pp=pred[pred['sample'].eq(sample)].set_index('cell_id').reindex(f.index)
   pos=f[['x_centroid','y_centroid']].to_numpy()
   epi=lab.isin(xb.EPITHELIUM).to_numpy() & (pp.highest_class.eq('E')&pp.model_score.ge(.8)).to_numpy()
   n=lab.eq('Neutrophil').to_numpy(dtype=bool)|(pp.highest_class.eq('N')&pp.model_score.ge(.8)).to_numpy()
   panel=f[xb.PANEL].sum(axis=1).values
   fragments.append(pd.DataFrame({'patient':targets.at[sample], 'sample':sample,'x':pos[:,0],'y':pos[:,1],'dual_epi':epi,'any_neut':n,'panel':panel}))
 all_cells=pd.concat(fragments,ignore_index=True)
 all_cells.to_parquet(archive,index=False)
rows=[]
for (patient,sample),f in all_cells.groupby(['patient','sample']):
 pos=f[['x','y']].to_numpy()
 epi=f.dual_epi.to_numpy(); n=f.any_neut.to_numpy();panel=f.panel.to_numpy()
 for ref,mask in [('any_neutrophil_call',n),('any_cell_outside_dual_epithelium',~epi)]:
  assert mask.any() and not (mask&epi).any()
  dist=cKDTree(pos[mask]).query(pos[epi])[0]
  for radius in [0,10,20,30]:
   keep=dist>radius
   inside=panel[epi][keep].sum()
   rows.append([patient,sample,ref,radius,len(panel),int(epi.sum()),int(mask.sum()),int(keep.sum()),int(panel.sum()),int(panel[epi].sum()),int(inside),inside/panel.sum(),inside/panel[epi].sum()])
o=pd.DataFrame(rows,columns='patient sample excluded_class radius_um all_cells dual_epi_cells reference_cells retained_epi_cells all_molecules epi_molecules retained_molecules share_all retained_epi_fraction'.split())
assert len(o)==80 and o.patient.nunique()==10
o.to_csv(root/'phase6/results/xenium_neighborhood.tsv',sep='\t',index=False)
print(o.groupby(['excluded_class','radius_um'])[['share_all','retained_epi_fraction']].median())
