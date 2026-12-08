"""Protein-defined neutrophil abundance in the published CRC tissue microarrays."""
import hashlib,json
import pandas as pd
from pathlib import Path
import requests
r=Path(__file__).resolve().parents[2];h=r/'phase6';p=h/'inputs/IMC_data_aggregated_crc_atlas.csv'
u='https://ftp.ebi.ac.uk/biostudies/fire/S-BIAD/208/S-BIAD2208/Files/IMC/IMC_data_aggregated_crc_atlas.csv'
if not p.exists() or p.stat().st_size!=222211048:
 with requests.get(u,stream=True,timeout=(20,120)) as resp:
  resp.raise_for_status()
  with p.with_suffix('.part').open('wb') as fh:
   for block in resp.iter_content(2**20):fh.write(block)
 assert p.with_suffix('.part').stat().st_size==222211048
 p.with_suffix('.part').replace(p)
data=pd.read_csv(p,usecols=['Cell_id','Filename','patient','tissue','cname_lumped','celltype'])
assert not data[['patient','tissue','Filename','Cell_id']].isna().any().any()
assert not data.duplicated(['Filename','Cell_id']).any()
print(data.groupby('tissue').patient.nunique(),data.cname_lumped.value_counts().to_dict())
data['neut']=data.cname_lumped.eq('Neutrophils');assert data.neut.equals(data.celltype.eq('Neutrophils'))
summary=data.groupby(['patient','tissue']).agg(roi=('Filename','nunique'),cells=('Cell_id','size'),neutrophils=('neut','sum')).reset_index()
summary['fraction']=summary.neutrophils/summary.cells
summary.to_csv(h/'results/IMC_patient_fractions.tsv',sep='\t',index=False)
desc=summary.groupby('tissue').fraction.agg(['count','min','median','max']);print(desc)
with p.open('rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
(h/'inputs/IMC_source.json').write_text(json.dumps({'url':u,'bytes':p.stat().st_size,'sha256':sha,'patients':int(data.patient.nunique()),'cells':len(data),'regions':int(data.Filename.nunique())},indent=2))
