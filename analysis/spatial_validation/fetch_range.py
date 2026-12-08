"""Fetch deposited objects, checking repository MD5s, with bounded parallel HTTP ranges."""
import hashlib
import pandas as pd
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests
from fetch import RAW
from time import sleep

def retrieve(url,expected,md5):
    output=RAW/url.rsplit('/',1)[-1]
    if output.exists():
        with output.open('rb') as f:
            assert hashlib.file_digest(f,'md5').hexdigest()==md5
        return output
    temp=output.with_name(output.name+'.ranges')
    blocksize=8*1024**2
    chunks=[(i,min(expected-1,i+blocksize-1)) for i in range(0,expected,blocksize)]
    def fetch(interval):
        a,b=interval
        for attempt in range(4):
            try:
                r=requests.get(url,headers={'Range':f'bytes={a}-{b}'},timeout=(20,55))
                r.raise_for_status()
                assert r.status_code==206 and r.headers['Content-Range'].startswith(f'bytes {a}-{b}/') and len(r.content)==b-a+1
                return r.content
            except (requests.RequestException,AssertionError):
                if attempt==3:raise
                sleep(2**attempt)
    with temp.open('wb') as file, ThreadPoolExecutor(max_workers=8) as pool:
        for block in pool.map(fetch,chunks):file.write(block)
    with temp.open('rb') as f: assert hashlib.file_digest(f,'md5').hexdigest()==md5
    temp.replace(output)
    print(output.name,output.stat().st_size,flush=True)
    return output
if __name__=='__main__':
    base='https://objects.liquidweb.services/smi-public/wtx_manuscript/colon_discovery/'
    get_targets=[
      (base+'S0_metadata_file.csv.gz',39073339,'0481ac2b1491cfd2bfa8fafd757538c5'),
      (base+'S0_exprMat_file.csv.gz',879595204,'2463590b334f8b52793c5225a13fd9f7'),
      ('https://zenodo.org/records/17671259/files/Nanostring_GeoMx.zip',123560897,'dfe8b4548d394bce378919aeb069920c')
    ]
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs=[pool.submit(retrieve,*values) for values in [get_targets[2],get_targets[0],get_targets[1]]]
        for j in jobs:j.result()
    rows=[]
    for url,size,md5 in get_targets:
        f=RAW/url.rsplit('/',1)[-1]
        with f.open('rb') as handle:
            digest=hashlib.file_digest(handle,'sha256').hexdigest()
        rows.append(dict(file=f.name,url=url,bytes=size,source_MD5=md5,sha256=digest))
    pd.DataFrame(rows).to_csv(RAW.parent/'source_files_ranged.tsv',sep='\t',index=False)
