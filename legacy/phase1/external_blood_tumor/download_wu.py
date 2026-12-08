from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import hashlib
import json
import os
import time
import requests

here=Path(__file__).resolve().parent
record=json.loads((here/'Wu_zenodo_15508679.json').read_text(encoding='utf8'))
cache=here/'wu_inputs';cache.mkdir(exist_ok=True)
chunks=cache/'parts';chunks.mkdir(exist_ok=True)
files=[x for x in record['files'] if x['key'] in ['PCneu_metadata.rda','NEU_exprmat.rda']]

def part(f,start,end):
    dst=chunks/f"{f['key']}_{start:012}"
    if dst.exists() and dst.stat().st_size==end-start+1:return
    url=f['links']['self']
    for i in range(6):
        try:
            with requests.get(url,headers={'Range':f'bytes={start}-{end}'},stream=True,timeout=(8,55)) as q:
                q.raise_for_status()
                assert q.headers.get('Content-Range')==f"bytes {start}-{end}/{f['size']}"
                temp=dst.with_suffix(dst.suffix+'.partial')
                with temp.open('wb') as h:
                    for b in q.iter_content(512*1024):h.write(b)
                assert temp.stat().st_size==end-start+1
                os.replace(temp,dst)
            return
        except (requests.RequestException,AssertionError) as err:
            if i==5:raise
            print(f['key'],start,'retry',i+1,str(err)[:60],flush=True);time.sleep(min(2**i,10))

for f in sorted(files,key=lambda x:x['size']):
    blocks=[(i,min(i+16*1024*1024,f['size'])-1) for i in range(0,f['size'],16*1024*1024)]
    final=cache/f['key']
    if final.exists():
        with final.open('rb') as h:
            if hashlib.file_digest(h,'md5').hexdigest()==f['checksum'][4:]:continue
    with ThreadPoolExecutor(max_workers=5) as ex:
        futs=[ex.submit(part,f,i,j) for i,j in blocks]
        for n,res in enumerate(as_completed(futs),1):
            res.result()
            if n%12==0:print(f['key'],'chunks',n,'/',len(futs),flush=True)
    with final.open('wb') as h:
        for start,end in blocks:
            src=chunks/f"{f['key']}_{start:012}"
            h.write(src.read_bytes())
    with final.open('rb') as h:md=hashlib.file_digest(h,'md5').hexdigest()
    assert md==f['checksum'][4:] and final.stat().st_size==f['size']
    for start,end in blocks:(chunks/f"{f['key']}_{start:012}").unlink()
    print('verified',f['key'],f['size'],md,flush=True)
