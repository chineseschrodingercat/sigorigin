"""Standalone replay for the four clinical-indication tumor attribution analyses."""
import argparse,json,os,shutil,subprocess,sys
from pathlib import Path
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
def combine(d):
    tables=[]
    s=pd.read_csv(d/'lung_extended_UKIM_patient_fractions.tsv',sep='\t')
    s=s.assign(source='Salcher UKIM-V',unit=s.donor_id,label_method='author label',share=s.fraction)
    tables.append(s)
    for name,label in [('bladder_marker_attribution','Tran bladder'),('renal_GSE159115_marker_attribution','Zhang ccRCC'),('melanoma_patient_fractions','Pozniak melanoma')]:
        x=pd.read_csv(d/(name+'.tsv'),sep='\t')
        x=x[x.marker_min.eq(2)].copy()
        if 'timepoint' in x:x=x[x.timepoint.eq('BT')]
        if name.startswith('bladder'):x=x[x['sample']!='Patient7B']
        x['source']=label;x['unit']=x.patient.astype(str);x['label_method']=np.where(x.lineage.eq('Malignant'),'author malignant subset','marker gates')
        tables.append(x)
    q=pd.concat(tables)
    assert q.groupby(['source','unit']).share.sum().sub(1).abs().max()<1e-10
    observed=q.groupby('source').agg(patients=('unit','nunique'),cells=('n_cells','sum'),panel_umi=('panel_umi','sum'))
    assert observed.loc['Salcher UKIM-V'].tolist()==[17,65766,1067108]
    assert observed.loc['Tran bladder'].tolist()==[8,55916,197869]
    assert observed.loc['Zhang ccRCC'].tolist()==[7,17665,139154]
    assert observed.loc['Pozniak melanoma'].tolist()==[22,33479,572123]
    q[['source','unit','label_method','lineage','n_cells','panel_umi','share']].to_csv(d/'four_cancer_patient_sources.tsv',index=False,sep='\t')
    observed.to_csv(d/'four_cancer_coverage.tsv',sep='\t')
def run():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data-dir',type=Path,required=True,help='Directory for public inputs and derived results')
    ap.add_argument('--stage',choices=['all','fetch','analyze','combine'],default='all')
    a=ap.parse_args();d=a.data_dir.resolve();d.mkdir(parents=True,exist_ok=True)
    env=dict(os.environ,NEUTIFN_ATTRIBUTION_DATA=str(d))
    def call(args):subprocess.run(args,env=env,check=True)
    if a.stage in ['all','fetch']:
        call([sys.executable,str(HERE/'fetch_atlas.py'),'lung_extended'])
        call([sys.executable,str(HERE/'fetch_clinical_tumors.py')])
        # renal.py retrieves original GEO family and count archive when necessary.
        call([sys.executable,str(HERE/'renal.py')])
    if a.stage in ['all','analyze']:
        for name,args in [('salcher.py',['lung_extended']),('marker_attribution.py',[]),('renal.py',[])]:
            call([sys.executable,str(HERE/name),*args])
        r=shutil.which('Rscript')
        if not r:raise RuntimeError('Rscript with the Matrix package is required')
        for name in ['inspect_melanoma.R','label_melanoma.R']:call([r,str(HERE/name)])
        call([sys.executable,str(HERE/'melanoma.py')])
        call([r,str(HERE/'rank_melanoma.R')])
        call([sys.executable,str(HERE/'rank_melanoma.py')])
    if a.stage in ['all','analyze','combine']:combine(d)
if __name__=='__main__':run()
