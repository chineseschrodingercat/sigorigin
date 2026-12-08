"""Recover original transcript files by explicit, checksummed HTTP byte ranges."""
from pathlib import Path
import csv, concurrent.futures as futures, hashlib, json, os, threading, time
import requests
root=Path(__file__).resolve().parents[2];out=root/'phase7/inputs/xenium_raw';out.mkdir(parents=True,exist_ok=True)
manifest=json.loads((root/'phase7/inputs/Xenium_transcript_sources.json').read_text())
regions={'slide2_region1','run2_crc_e_c','run2_crc_f_c','run2_crc_g_c','run2_crc_h_c','run2_crc_i_c','slide5_region1','slide6_region1'}
base='https://ftp.ebi.ac.uk/biostudies/fire/S-BIAD/208/S-BIAD2208/Files/'
items=sorted([{'path':x['url'].removeprefix(base),'size':x['bytes']} for x in manifest if x['region'] in regions],key=lambda x:x['size'])
assert len(items)==8
lock=threading.Lock(); work=[]; jobs={}; span=16*1024**2
for x in items:
 p=out/(x['path'].split('/')[-2]+'.parquet'); n=int(x['size']); url=base+x['path']
 if p.exists() and p.stat().st_size==n:continue
 tmp=p.with_suffix('.part'); log=p.with_suffix('.chunks.tsv')
 if not tmp.exists():
  with tmp.open('wb') as f:f.truncate(n)
 seen=set()
 if log.exists():
  with log.open() as fd:seen={int(line.split('\t')[0]) for line in fd if line.strip()}
 starts=list(range(0,n,span));jobs[p]=(tmp,log,n,url,set(starts),seen)
 for a in starts:
  if a not in seen:work.append((p,a,min(n,a+span)-1))
def get(arg):
 p,first,last=arg;tmp,log,n,url,starts,seen=jobs[p]
 for attempt in range(5):
  try:
   with requests.get(url,headers={'Range':f'bytes={first}-{last}','Accept-Encoding':'identity'},stream=True,timeout=(12,75)) as response:
    response.raise_for_status()
    assert response.status_code==206 and response.headers.get('Content-Range')==f'bytes {first}-{last}/{n}',(response.status_code,response.headers.get('Content-Range'))
    with tmp.open('r+b') as fh:
     fh.seek(first);nbytes=0;digest=hashlib.sha256()
     for chunk in response.iter_content(2**19):
      fh.write(chunk);digest.update(chunk);nbytes+=len(chunk)
    assert nbytes==last-first+1
   with lock:
    with log.open('a') as f:f.write(f'{first}\t{last}\t{digest.hexdigest()}\n')
    seen.add(first)
    if seen==starts:
     tmp.replace(p);print('Complete',p.name,n,flush=True)
   return
  except (requests.RequestException,AssertionError,OSError) as err:
   if attempt==4:raise
   time.sleep(1+attempt)
with futures.ThreadPoolExecutor(max_workers=10) as pool:list(pool.map(get,work))
for source in manifest:
 with (out/(source['region']+'.parquet')).open('rb') as handle:
  if hashlib.file_digest(handle,'sha256').hexdigest()!=source['sha256']:
   raise ValueError('Xenium checksum mismatch: '+source['region'])
print('All eight scans complete and verified',flush=True)
