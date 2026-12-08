"""Inspect public NCT03414684 package members, panel coverage and RNA-sample linking fields."""
from io import BytesIO
import zipfile

import numpy as np
import pandas as pd

from ispy_inputs import OUT, PROJECT, external, save, sha


BASE = 'https://static-content.springer.com/esm/art%3A10.1038%2Fs41467-026-73085-1/MediaObjects/41467_2026_73085_'


def main():
    source = external('NCT03414684_source_data.zip', BASE+'MOESM4_ESM.zip')
    supplement = external('NCT03414684_supplement.pdf', BASE+'MOESM1_ESM.pdf')
    info = {'registry':'https://clinicaltrials.gov/study/NCT03414684',
            'publication':'https://www.nature.com/articles/s41467-026-73085-1',
            'source_url':BASE+'MOESM4_ESM.zip','source_bytes':source.stat().st_size,'source_sha256':sha(source),
            'supplement_url':BASE+'MOESM1_ESM.pdf','supplement_sha256':sha(supplement)}
    markers = pd.read_csv(PROJECT/'phase0'/'clinical'/'results'/'signature_gene_coverage.csv')
    with zipfile.ZipFile(source) as z:
        assert z.testzip() is None
        members = z.namelist()
        csvs = [f for f in members if f.endswith('.csv')]
        info['source_members'] = len(members)
        clinical = pd.read_csv(z.open('SourceData_Supp_Table7.csv'))
        mitt = pd.read_csv(z.open('SourceData_MS_Table2.csv'))
        assert clinical.casenum.is_unique and mitt.casenum.is_unique
        info['distinct_patients_by_arm_full'] = clinical.arm.value_counts().to_dict()
        info['distinct_patients_by_arm_mITT'] = mitt.arm.value_counts().to_dict()
        headers = {name:pd.read_csv(z.open(name), nrows=0).columns.tolist() for name in csvs}
        books = [f for f in members if f.endswith('.xlsx')]
        for name in books:
            workbook = pd.ExcelFile(BytesIO(z.read(name)))
            for sheet in workbook.sheet_names:
                headers[name+'/'+sheet] = workbook.parse(sheet, nrows=0).columns.astype(str).tolist()
        rna = pd.ExcelFile(BytesIO(z.read('SourceData_Supp_Figure7.xlsx')))
        raw = rna.parse('RNA_merged_rsem_counts', usecols=[0]).iloc[:,0]
        raw_symbols = set(raw.str.extract(r'^ENSG\d+\.\d+_\d+_(.+)$', expand=False).dropna())
        sample_ids = headers['SourceData_Supp_Figure7.xlsx/RNA_merged_rsem_counts'][1:]
        qc_symbols = set(rna.parse('Supp7D_tpms_zscored_qc', usecols=[0]).iloc[:,0].astype(str))
        qc_preview = rna.parse('Supp7D_tpms_zscored_qc', nrows=10).iloc[:,1:].to_numpy(dtype=float)
        clinical_time_fields = {}
        for name,hdr in headers.items():
            if name.startswith('SourceData_Supp_Figure7.xlsx/'):continue
            matched = [f for f in hdr if any(x in f.lower() for x in ['sample','timepoint','biopsy','specimen','visit'])]
            if matched:clinical_time_fields[name]=matched
        strings_in_clinical = {}
        for name in csvs:
            c = pd.read_csv(z.open(name),dtype=str).fillna('')
            strings_in_clinical[name]=int(c.isin(sample_ids).sum().sum())
        info.update({'raw_count_rows':int(len(raw)), 'raw_count_columns':len(sample_ids),
            'distinct_RNA_sample_ids':len(set(sample_ids)), 'RNA_sheet_names':rna.sheet_names,
            'full_sample_ids_annotated_in_subtype_sheet':len(set(rna.parse('Supp7E_rna-subtype-classify')['sample'])&set(sample_ids)),
            'subtype_sheet_fields':headers['SourceData_Supp_Figure7.xlsx/Supp7E_rna-subtype-classify'],
            'zscored_TPM_unique_gene_symbols':len(qc_symbols),
            'zscored_TPM_first_10_genes_max_abs_mean':float(np.max(np.abs(qc_preview.mean(axis=1)))),
            'zscored_TPM_first_10_genes_min_population_SD':float(np.min(qc_preview.std(axis=1))),
            'zscored_TPM_first_10_genes_max_population_SD':float(np.max(qc_preview.std(axis=1))),
            'direct_frozen_gene_symbols_in_count_sheet':{s:len(set(g.gene)&raw_symbols) for s,g in markers.groupby('signature')},
            'direct_frozen_gene_symbols_in_zscored_sheet':{s:len(set(g.gene)&qc_symbols) for s,g in markers.groupby('signature')},
            'n_csvs_checked_for_full_RNA_ids':len(strings_in_clinical),
            'full_sample_id_found_in_any_clinical_csv':sum(strings_in_clinical.values()),
            'clinically_named_sampling_fields_outside_RNA_workbook':clinical_time_fields,
            'RNA_sample_labels_containing_mismatch':sum('mismatch' in s.lower() for s in sample_ids),
            'publication_total_patients_with_sequence':44, 'publication_total_baseline_libraries':39,
            'publication_baseline_RNA_combination':22,'publication_baseline_RNA_control':17,
            'interpretation':'No explicit public RNA library to baseline-timepoint/case crosswalk located in this source package. Clinical timepoints outside the RNA workbook belong to response or ctDNA. Gene z-scoring removes within-sample TPM ranking. No patient-level signature vs outcome was fitted for this candidate.'})
    save('NCT03414684_source_audit.json',info)


if __name__=='__main__':
    main()
