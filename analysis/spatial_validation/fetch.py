"""Retrieve independent spatial data from the depositing laboratory and Human Protein Atlas."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import csv
import hashlib
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / 'data/spatial_validation/raw'
RAW.mkdir(parents=True, exist_ok=True)
PANEL = 'APOL6 GBP1 HERC5 IFI6 IFIT1 IFIT2 IFIT3 IRF7 ISG15 MX1 PARP14 PARP9 RSAD2 UBE2L6 XAF1'.split()
SAMPLES = {'P1CRC':'GSM8594567', 'P2CRC':'GSM8594568', 'P5CRC':'GSM8594569'}
def get(url):
    session = requests.Session()
    session.mount('https://', HTTPAdapter(max_retries=Retry(total=4, backoff_factor=1,status_forcelist=[429,502,503,504])))
    dest = RAW / url.split('/')[-1]
    if not dest.is_file():
        with session.get(url, stream=True, timeout=(15,120)) as response:
            response.raise_for_status()
            part = dest.with_suffix(dest.suffix+'.part')
            with part.open('wb') as file:
                for block in response.iter_content(1048576):
                    file.write(block)
            if 'Content-Length' in response.headers and 'Content-Encoding' not in response.headers:
                assert part.stat().st_size == int(response.headers['Content-Length'])
            part.replace(dest)
    with dest.open('rb') as file:
        digest = hashlib.file_digest(file,'sha256').hexdigest()
    print(dest.name, dest.stat().st_size, flush=True)
    return [dest.name,url,dest.stat().st_size,digest]
if __name__ == '__main__':
    urls = []
    for patient, accession in SAMPLES.items():
        prefix=f'https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM8594nnn/{accession}/suppl/{accession}_{patient}'
        urls.extend([prefix+'_Metadata.parquet.gz',prefix+'_filtered_feature_bc_matrix.h5'])
    urls.extend([
        'https://www.proteinatlas.org/download/tsv/cancer_data.tsv.zip',
        'https://brukerspatialbiology.com/wp-content/uploads/2023/06/LBL-11190-04-Human-6k-Discovery-Gene-List.xlsx',
        'https://pmc-oa-opendata.s3.amazonaws.com/PMC11294822.1/cd-23-1300_table_s2_suppst2.xlsx',
    ])
    catalog='https://raw.githubusercontent.com/MagdalenaMat/Spatial_MAC_Map/main/browser/src/lib/files.json'
    selected={'sample_clinical_data_Spatial_Mac_Map.xlsx','tissue_region_meta_data_CODEX_spatial_MAC_Map.csv',
              'CODEX_AnnData_combined_expression_and_metadata.h5ad'}
    catalog_response=requests.get(catalog,timeout=30)
    catalog_response.raise_for_status()
    matches=[x for x in catalog_response.json()['files'] if x.rsplit('/',1)[-1] in selected]
    assert len(matches)==len(selected)
    urls.extend('https://storage.googleapis.com/spatial-mac-data/'+x for x in matches)
    with ThreadPoolExecutor(max_workers=8) as pool:
        records=list(pool.map(get,urls))
    with (RAW.parent/'source_files.tsv').open('w',newline='',encoding='utf-8') as file:
        writer=csv.writer(file,delimiter='\t')
        writer.writerow(['file','url','bytes','sha256'])
        writer.writerows(records)

