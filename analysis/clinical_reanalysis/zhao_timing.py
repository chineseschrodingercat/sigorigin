from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd
import requests
from lxml import etree

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'data/clinical_reanalysis'
RAW=OUT/'raw'

def attributes(accession):
    file=RAW/'Zhao_biosample'/f'{accession}.xml'
    file.parent.mkdir(parents=True,exist_ok=True)
    if not file.exists():
        response=requests.get(f'https://www.ebi.ac.uk/ena/browser/api/xml/{accession}',timeout=30)
        response.raise_for_status()
        file.write_bytes(response.content)
    entries=etree.parse(file).xpath('//SAMPLE_ATTRIBUTE')
    data={e.findtext('TAG'):e.findtext('VALUE') for e in entries}
    return accession,data['isolate'],data.get('Date of Surgery')

if __name__=='__main__':
    run=pd.read_csv(RAW/'PRJNA482620_ena.tsv',sep='\t').query('library_strategy=="RNA-Seq"')
    with ThreadPoolExecutor(8) as pool:
        a=pd.DataFrame(list(pool.map(attributes,run.sample_accession.unique())),columns=['sample_accession','patient','surgery'])
    tbl=pd.read_excel(RAW/'Zhao_supplement.xlsx',sheet_name='Table S1',header=1)
    tbl=tbl[['Patient #','Date started PD1 Inhibitor','Response to PD1?']].rename(columns={'Patient #':'patient','Date started PD1 Inhibitor':'first_dose','Response to PD1?':'response'})
    tbl=tbl[tbl.patient.astype(str).str.fullmatch(r'\d+')].copy()
    tbl.patient=tbl.patient.astype(str)
    z=run.merge(a,on='sample_accession',validate='many_to_one').merge(tbl,on='patient',validate='many_to_one',how='left')
    for c in ['surgery','first_dose']:z[c]=pd.to_datetime(z[c],errors='coerce')
    z['days_to_dose']=(z.surgery-z.first_dose).dt.days
    z['timepoint']=z.days_to_dose.map(lambda x:'Unverified' if pd.isna(x) else 'PRE' if x<0 else 'POST' if x>0 else 'Same-day')
    # Retain signed interval and pseudonymous IDs; absolute dates are unnecessary in derived results.
    z[['run_accession','sample_accession','patient','days_to_dose','timepoint','response']].sort_values('run_accession').to_csv(OUT/'Zhao_timing.tsv',sep='\t',index=False)
    print(z.groupby('timepoint').patient.agg(['count','nunique']))
