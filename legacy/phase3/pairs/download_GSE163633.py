from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
import os,time,requests

out=Path(__file__).resolve().parent
url='http://ftp.ncbi.nlm.nih.gov/geo/series/GSE163nnn/GSE163633/suppl/GSE163633_RAW.tar'
size=835092480;chunk=16*1024*1024
dest=out/'GSE163633_RAW.tar';parts=out/'GSE163633_parts';parts.mkdir(exist_ok=True)
def get(start):
    end=min(size,start+chunk)-1;p=parts/str(start)
    if p.is_file() and p.stat().st_size==end-start+1:return
    for i in range(10):
        try:
            variants=[url.replace('http:','https:'),url,url.replace('http:','https:')+'?download=1',url+'?raw=1']
            with requests.get(variants[i%4],headers={'Range':f'bytes={start}-{end}','Accept-Encoding':'identity'},stream=True,timeout=(8,60)) as r:
                r.raise_for_status();assert r.headers['Content-Range']==f'bytes {start}-{end}/{size}'
                with p.with_suffix('.tmp').open('wb') as f:
                    for data in r.iter_content(512*1024):f.write(data)
                assert p.with_suffix('.tmp').stat().st_size==end-start+1
                os.replace(p.with_suffix('.tmp'),p)
            return
        except (requests.RequestException,AssertionError,KeyError):
            if i==9:raise
            time.sleep(1+2*i)
if not dest.exists():
    starts=list(range(0,size,chunk))
    with ThreadPoolExecutor(max_workers=4) as ex:
        for k,f in enumerate(as_completed([ex.submit(get,s) for s in starts]),1):
            f.result()
            if k%12==0:print(k,'/',len(starts),flush=True)
    with dest.with_suffix('.tmp').open('wb') as f:
        for s in starts:f.write((parts/str(s)).read_bytes())
    assert dest.with_suffix('.tmp').stat().st_size==size
    os.replace(dest.with_suffix('.tmp'),dest)
    for s in starts:(parts/str(s)).unlink()
