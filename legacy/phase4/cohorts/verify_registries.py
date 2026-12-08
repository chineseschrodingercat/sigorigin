"""Check the public HRA/BioProject records and the HTAN R7 blood-to-file provenance."""
import json
from pathlib import Path
import hashlib
import pandas as pd

root = Path(__file__).resolve().parent
def read(name):
    return json.loads((root/name).read_text(encoding='utf8'))
registry=[]
for name in ['hra_s','project_hra','hra_ctrl','project_detail','project_biosamples','project_omix','fudan_treg_omix','cn_ngdc_omix_title','fudan_project_gsa','zen_accession','geo_exact_accession','geo_try_title','sra_accessions','datacite_accession','datacite_relation']:
    j=read(name+'.json')
    if 'result' in j:
        d=j['result']['data'];n=d['recordsTotal']; records=d['data']
    elif 'esearchresult' in j:n=j['esearchresult']['count'];records=[]
    elif 'meta' in j:n=j['meta']['total'];records=[]
    else:n=j['hits']['total'];records=[]
    registry.append(dict(saved_request=name,records=int(n),access_state=records[0]['attrs'].get('Release state','') if records else ''))
pd.DataFrame(registry).to_csv(root/'registry_checks.tsv',sep='\t',index=False)
manifest=read('htan_manifest.json')
assert manifest['release']=='r7'
for t in manifest['tables']:
    f=root/t['file']
    if f.exists():assert hashlib.sha256(f.read_bytes()).hexdigest()==t['sha256'],str(f)
bios=pd.read_parquet(root/'biospecimen.parquet')
files=pd.read_parquet(root/'id_provenance.parquet')
clin=pd.read_parquet(root/'clinical_tier1_diagnosis.parquet')
files=files.loc[files.Component.str.fullmatch('ScRNA-seqLevel[1-4]',na=False)]
fields=['Biospecimen_Type','Site_of_Resection_or_Biopsy','Acquisition_Method_Type','Acquisition_Method_Other_Specify','Timepoint_Label']
blood=bios[fields].fillna('').apply(lambda c:c.str.contains('blood|buffy|PBMC|venipuncture',case=False,regex=True)).any(axis=1)
ids=set(bios.loc[blood,'HTAN_Biospecimen_ID'])
files=files.loc[files.HTAN_Participant_ID.notna()].copy()
blood_donors=files.loc[files.HTAN_Originating_Biospecimen_ID.isin(ids),'HTAN_Participant_ID'].unique()
assert len(blood_donors)==27
part=files[files.HTAN_Participant_ID.isin(blood_donors)]
part=part[['HTAN_Participant_ID','HTAN_Originating_Biospecimen_ID','HTAN_Center']].drop_duplicates()
part=part.merge(bios[['HTAN_Biospecimen_ID',*fields,'Tumor_Tissue_Type','Preservation_Method']].drop_duplicates('HTAN_Biospecimen_ID'),
      left_on='HTAN_Originating_Biospecimen_ID',right_on='HTAN_Biospecimen_ID',how='left',validate='m:1')
part=part.merge(clin[['HTAN_Participant_ID','Primary_Diagnosis']].drop_duplicates(),on='HTAN_Participant_ID',how='left')
part.to_csv(root/'HTAN_blood_donor_specimens.tsv',sep='\t',index=False)
seq=pd.read_parquet(root/'scRNAseq_level1_metadata.parquet')
ns=seq.loc[seq.Filename.str.contains('NB_7767_943|NB_7767_820',na=False),['HTAN_Data_File_ID','Filename','Nucleic_Acid_Source','Single_Cell_Isolation_Method']]
assert len(ns)==24 and ns.Nucleic_Acid_Source.eq('Single Nucleus').all()
ns.to_csv(root/'HTAN_NB_false_match.tsv',sep='\t',index=False)
print(manifest['release'],len(bios),len(ids),len(files),len(blood_donors),len(ns))
