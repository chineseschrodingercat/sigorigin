"""Verify the public trial identifier namespaces and the early-TNBC GEO case inventory."""
import csv
import gzip
import hashlib
import json
from pathlib import Path
import tarfile

import h5py
import pandas as pd


HERE=Path(__file__).resolve().parent;SRC=HERE/'sources';OUT=HERE/'results'


def metadata(filename):
    fields={}
    with gzip.open(SRC/filename,'rt') as fh:
        for row in csv.reader(fh,delimiter='\t'):
            if not row:continue
            if row[0]=='!series_matrix_table_begin':break
            if row[0]=='!Sample_characteristics_ch1':
                parts=[v.split(': ',1) for v in row[1:]]
                fields[parts[0][0]]=[v[1] for v in parts]
            if row[0]=='!Sample_title':fields['title']=row[1:]
    return pd.DataFrame(fields)


def sha(path):
    with path.open('rb') as fh:return hashlib.file_digest(fh,'sha256').hexdigest()


def main():
    geo=metadata('NeoTRIP_series_matrix.txt.gz');basal=geo[geo.timepoint.eq('Baseline')]
    with gzip.open(SRC/'NeoTRIP_GSE319641_TPM_ComBat.txt.gz','rt') as fi:cols=next(csv.reader(fi,delimiter='\t'))[3:]
    assert len(cols)==len(geo) and set(cols)==set(geo['patient id']+'_'+geo.timepoint)
    phen=pd.read_csv(SRC/'NeoTRIP_Wang_Cramer_clinical.csv');pret=phen[phen.BiopsyPhase.eq('Baseline')]
    assert pret.PatientID.is_unique
    with h5py.File(SRC/'NeoTRIP_QUICHE.h5ad') as meta:
        quiche=set(meta['obs/Patient_ID/categories'].asstr()[:]);arms=meta['obs/Arm/categories'].asstr()[:].tolist()
    assert quiche.issubset(set(pret.PatientID))
    breast=metadata('GSE305078_series_matrix.txt.gz');filelist=pd.read_csv(SRC/'GSE305078_filelist.txt',sep='\t')
    expected=filelist[filelist['#Archive/File'].eq('File')].set_index('Name').Size.to_dict()
    with tarfile.open(SRC/'GSE305078_RAW.tar') as t:members={m.name.lstrip('./'):m.size for m in t if m.isfile()}
    assert members==expected
    info={'NeoTRIP':{'RNA_matrix_and_metadata':len(geo),'baseline_expression':len(basal),'D1C2_expression':len(geo)-len(basal),
        'public_image_clinical_cases_all_timepoints':phen.PatientID.nunique(),'baseline_image_cases_by_arm':pret.groupby('Arm').PatientID.nunique().to_dict(),
        'RNA_ID_to_baseline_imaging_ID_exact':len(set(basal['patient id'])&set(pret.PatientID)),
        'RNA_ID_examples':sorted(basal['patient id'].unique())[:3], 'imaging_ID_examples':sorted(pret.PatientID.unique())[:3],
        'QUICHE_cases':len(quiche),'QUICHE_arm_labels':arms,'QUICHE_overlap_with_baseline_image_clinical_IDs':len(quiche&set(pret.PatientID)),
        'RNA':'https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE319641','authors_guide':'https://github.com/mdugo/Early_GEP_NeoTRIP',
        'image_clinical_csv':'https://raw.githubusercontent.com/emcramer/tme-trajectory-landscape/master/data/wang_clinical.csv',
        'QUICHE':'https://zenodo.org/records/14290163','tested_trial_arm_association':False},
        'GSE305078':{'official_source':'https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE305078','original_paper':'https://doi.org/10.1126/scitranslmed.adj7808',
        'authors_processed_public_GEO_assays':len(breast),'stages':breast.Stage.value_counts().to_dict(),'metadata_fields':breast.columns.tolist(),
        'verified_downloaded_files':len(members),'archive_bytes':(SRC/'GSE305078_RAW.tar').stat().st_size,
        'rna_cases_with_publicly_verified_patient_specific_pCR_link_in_reviewed_files':0,
        'published_reanalysis':'https://pmc.ncbi.nlm.nih.gov/articles/PMC13553622/',
        'secondary_summary':'18 neoadjuvant chemoimmunotherapy patients, 10 pCR and 8 others. This aggregate cannot map a patient.'},
        'other_same_backbone_checks':[
        {'trial':'NeoPembrOV','primary_source':'https://doi.org/10.1038/s41467-024-47000-5','check':'Authors explicitly used different identifiers for the public gene matrix and supplementary patient information. Individual cross-link would require author access.'},
        {'trial':'TBCRC 043','primary_source':'https://pmc.ncbi.nlm.nih.gov/articles/PMC10722391/','check':'Publisher XML lists Supplement 3 eTable 4 participant characteristics and eTable 5 differential expression; no full case-level baseline expression matrix/accession found in the article. Supplement 4 is the data-sharing statement.'},
        {'trial':'GeparNuevo','primary_source':'https://github.com/tkarn/G9-HTG','check':'Each GeparNuevo gene has published arm-level OR/HR; the validation RData covers separate MEDI durvalumab, BrighTNess chemotherapy and SCAN-B cohorts. Those comparisons do not pair randomized trial arms from a single experiment.'},
        {'trial':'IMpassion130','primary_source':'https://pmc.ncbi.nlm.nih.gov/articles/PMC8328980/','check':'Qualified researchers may apply for individual data via Vivli; no anonymously downloadable RNA–outcome key verified.'},
        {'trial':'IMpassion031','primary_source':'https://ega-archive.org/datasets/EGAD50000001420','check':'Identified EGA data contain controlled-access clinical/ctDNA with response; no open baseline RNA–response crosswalk verified.'},
        {'trial':'NCT03414684','primary_source':'https://doi.org/10.1038/s41467-026-73085-1','check':'Phase 2 audited 74 longitudinal RNA libraries and 75 clinical patients; the 39 baseline libraries were not explicitly linked to case and timepoint in the public package.'}],
        'CRC_sources':{'gene_counts':'https://ftp.ncbi.nlm.nih.gov/geo/series/GSE236nnn/GSE236581/suppl/GSE236581_counts.mtx.gz',
            'clinical_S1':'https://ars.els-cdn.com/content/image/1-s2.0-S1535610824002344-mmc2.xlsx',
            'single_cell_GEO':'https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE236581',
            'published_study':'https://doi.org/10.1016/j.ccell.2024.06.009'}}
    for name in ['GSE236581_counts.mtx.gz','GSE236581_CancerCell_mmc2.xlsx','GSE236581_CRC-ICB_metadata.txt.gz','GSE236581_barcodes.tsv.gz','GSE236581_features.tsv.gz','GSE305078_RAW.tar','NeoTRIP_GSE319641_TPM_ComBat.txt.gz','NeoTRIP_QUICHE.h5ad','NeoTRIP_Wang_Cramer_clinical.csv']:
        info.setdefault('source_fingerprints',{})[name]={'bytes':(SRC/name).stat().st_size,'sha256':sha(SRC/name)}
    (OUT/'public_access_audit.json').write_text(json.dumps(info,indent=2,default=int)+'\n',encoding='utf8')


if __name__=='__main__':main()
